#!/usr/bin/env python3
"""Meta research loop for the hand-adapted pen-spin policies.

This is the "script of scripts" refactored from the two-day campaign: instead of
one fixed parameter search, it runs an explicit research loop per cell:

  1. **Splits**: T=845230-845357 (official 128), A/B/C (selection seeds),
     D/E (held-out test seeds), F (second held-out test range).
  2. **Diagnosis**: pass rate per start bucket b / per selection split; weak
     buckets and train-vs-selection gap are recorded for every round.
  3. **Hypothesis operators** (each is a small black-box search on the chosen
     training seeds, only using simulator rollouts; no networks/gradients/
     external data, and the emitted policy still only reads the 6 eye floats):
        hold_global   - cycle length hold (1 scalar)
        hold_bucket   - per-start-bucket cycle length (8 scalars)
        phase_sub     - per-coarse-sub-bucket start tick (64 scalars, optional)
        fine_phase    - per-eye-height-bin start tick (specialist; official only)
  4. **Selection & budget**: candidates are scored on training/selection seeds;
     an operator is accepted only if passes strictly increase; rounds stop at
     target or budget.  Held-out test seeds are evaluated only for reporting.
  5. **Outputs**: emitted script (verified model == script bit-for-bit), a
     per-cell report (rounds, diagnosis, metrics on train/guard/test) and an
     append-only experiment log.

Modes:
  official   train=T, target T>=80%, specialist fine_phase allowed; reports
             held-out guard/test to make overfit visible.
  generalize train=A+B+C, test=D+E, fine_phase forbidden; selects hold and
             per-bucket hold by multi-set validation.

Usage:
  .runtime/venv/bin/python runtime/meta_loop.py --mode official --cells base:hand-4,thick-adj:hand-4 --workers 10
  .runtime/venv/bin/python runtime/meta_loop.py --mode generalize --cells base:hand-5 --workers 10
"""
import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import generate_hand_policies as G

CELLS = [('base', 'hand-2'), ('base', 'hand-4'), ('base', 'hand-5'),
         ('thick-base', 'hand-1'), ('thick-base', 'hand-2'), ('thick-base', 'hand-4'), ('thick-base', 'hand-5'),
         ('thick-adj', 'hand-1'), ('thick-adj', 'hand-2'), ('thick-adj', 'hand-4'), ('thick-adj', 'hand-5')]
SPLITS = {
    'T': list(range(845230, 845358)),
    'A': list(range(845358, 845486)),
    'B': list(range(845486, 845614)),
    'C': list(range(845614, 845742)),
    'D': list(range(845742, 845870)),
    'E': list(range(845870, 845998)),
    'F': list(range(845998, 846126)),
}
_GCACHE = {}


def seed_info(cfg, seeds):
    """Return {seed: {b, sub, r, eye}} using the same drop/reading as evaluation."""
    import mujoco
    import simulate
    thick = G.CFG_SPECS[cfg]['thick']
    key = ('scene', thick)
    if key not in _GCACHE:
        m, _ = simulate.load_scene(str(G.SCENE), thick)
        _GCACHE[key] = (m, mujoco.MjData(m), {})
    m, d, cache = _GCACHE[key]
    for s in seeds:
        if s in cache:
            continue
        eye = simulate.drop(m, d, s)
        b, sub, r = G._bucket_sub(eye)
        cache[s] = {'b': b, 'sub': sub, 'r': r, 'eye': eye}
    return {s: cache[s] for s in seeds}


def load_factors():
    rob = json.loads((ROOT / 'data' / 'robustness.json').read_text())
    return {h['id']: [float(f['factor']) for f in h['factors']] for h in rob['hands']}


def load_params(cfg, hid, start):
    ck = json.loads((ROOT / 'data' / 'hand-policies' / f'{cfg}__{hid}.json').read_text())
    p = copy.deepcopy(ck['params'])
    if start in ('coarse', 'generalized'):
        p.pop('fine_phase', None)
    if start == 'generalized':
        gp = ROOT / 'runtime' / 'policies' / 'generalized' / G.script_name(cfg, hid)
        if gp.exists():
            q = G.params_from_script(gp)
            if q is not None:
                p = q
                p.pop('fine_phase', None)
    return p


def passes(rows):
    return sum(1 for r in rows if r[1])


def set_global_hold(p, h):
    q = copy.deepcopy(p)
    q['hold'] = int(h)
    q['holds'] = [int(h)] * 8
    q['bucket_hold'] = None
    q.pop('fine_phase', None)
    return q


def diagnose(rows, info):
    n = len(rows)
    overall = passes(rows)
    by_bucket = []
    for b in range(8):
        rs = [r for r in rows if info[r[0]]['b'] == b]
        by_bucket.append({'b': b, 'pass': passes(rs), 'total': len(rs),
                          'rate': round(passes(rs) / len(rs), 3) if rs else None})
    weak = sorted([x for x in by_bucket if x['total']], key=lambda x: (x['rate'], -x['total']))[:3]
    return {'overall': overall, 'total': n, 'rate': round(overall / n, 4) if n else 0.0,
            'byBucket': by_bucket, 'weakBuckets': weak}


def op_hold_global(pool, params, seeds, info, log, holds):
    cur = int(params.get('hold', 6))
    cands = [set_global_hold(params, h) for h in holds]
    res = pool.eval(cands, seeds=seeds)
    vals = [passes(r) for r in res]
    best = max(range(len(holds)), key=lambda i: (vals[i], holds[i] == cur, -abs(holds[i] - cur), -holds[i]))
    log(f'    hold_global: ' + ' '.join(f'h{h}={v}' for h, v in zip(holds, vals)) + f' -> h{holds[best]}')
    return cands[best], res[best], {'op': 'hold_global', 'scores': {str(h): v for h, v in zip(holds, vals)},
                                   'chosen': int(holds[best]), 'passes': int(vals[best])}


def op_hold_bucket(pool, params, seeds, info, log, radius=2, holds_override=None):
    base = copy.deepcopy(params)
    cur = int(base.get('hold', 6))
    old_bh = base.get('bucket_hold')
    old_bh = [int(x) for x in old_bh] if old_bh else [cur] * 8
    lo, hi = max(6, cur - radius), min(16, cur + radius)
    holds = ([int(x) for x in holds_override] if holds_override else list(range(lo, hi + 1)))
    base.pop('fine_phase', None)
    groups = {b: [s for s in seeds if info[s]['b'] == b] for b in range(8)}
    pairs, keys = [], []
    for b in range(8):
        if not groups[b]:
            continue
        for h in holds:
            q = copy.deepcopy(base)
            bh = list(old_bh)
            bh[b] = h
            q['bucket_hold'] = bh
            q['hold'] = cur
            q['holds'] = [cur] * 8
            pairs.append((q, groups[b]))
            keys.append((b, h))
    res = pool.eval_pairs(pairs, chunk=2)
    score = {}
    for (b, h), rows in zip(keys, res):
        score[(b, h)] = passes(rows)
    new_bh = list(old_bh)
    chosen = {}
    for b in range(8):
        if not groups[b]:
            chosen[str(b)] = old_bh[b]
            continue
        best = max(holds, key=lambda h: (score[(b, h)], h == old_bh[b], -abs(h - cur), -h))
        new_bh[b] = best
        chosen[str(b)] = best
    newp = copy.deepcopy(base)
    newp['bucket_hold'] = new_bh
    newp['hold'] = cur
    newp['holds'] = [cur] * 8
    rows = pool.eval([newp], seeds=seeds)[0]
    log(f'    hold_bucket (radius {radius}, holds {holds}): chosen {new_bh}; passes {passes(rows)}/{len(seeds)}')
    return newp, rows, {'op': 'hold_bucket', 'radius': radius, 'candidates': holds,
                        'chosen': new_bh, 'chosenByBucket': chosen,
                        'scoresByBucket': {str(b): {str(h): score.get((b, h)) for h in holds} for b in range(8)},
                        'passes': passes(rows)}


def op_fine_phase(pool, cfg, params, rows, thick, log):
    newp, newrows = G.stage_fine_phase(pool, cfg, params, rows, thick, log)
    return newp, newrows, {'op': 'fine_phase', 'passes': passes(newrows)}


def op_phase_sub(pool, params, seeds, info, log, offsets=None):
    base = copy.deepcopy(params)
    base.pop('fine_phase', None)
    offsets = offsets or [0, 6, 12, 18, 24, 30, 36, 42]
    phase = list(base['phase'])
    groups = {}
    for s in seeds:
        groups.setdefault(info[s]['sub'], []).append(s)
    pairs, keys = [], []
    for sub, ss in groups.items():
        cur = int(phase[sub])
        opts = sorted(set(offsets + [cur]))
        for o in opts:
            q = copy.deepcopy(base)
            ph = list(phase)
            ph[sub] = o
            q['phase'] = ph
            q.pop('fine_phase', None)
            pairs.append((q, ss))
            keys.append((sub, o))
    res = pool.eval_pairs(pairs, chunk=2)
    score = {}
    for (sub, o), rows in zip(keys, res):
        score[(sub, o)] = passes(rows)
    new_phase = list(phase)
    for sub, ss in groups.items():
        cur = int(phase[sub])
        opts = sorted(set(offsets + [cur]))
        best = max(opts, key=lambda o: (score[(sub, o)], o == cur, -abs(o - cur), -o))
        new_phase[sub] = best
    newp = copy.deepcopy(base)
    newp['phase'] = new_phase
    rows = pool.eval([newp], seeds=seeds)[0]
    log(f'    phase_sub: {len(groups)} sub-buckets scanned; passes {passes(rows)}/{len(seeds)}')
    return newp, rows, {'op': 'phase_sub', 'subs': len(groups), 'offsets': offsets, 'passes': passes(rows)}


def emit_and_verify(cfg, hid, p, out_dir, metrics):
    out_dir.mkdir(parents=True, exist_ok=True)
    sp = out_dir / G.script_name(cfg, hid)
    raw, _ = G._base_info(cfg)
    G.emit_script(cfg, hid, p, metrics, raw, sp)
    G.verify_script(sp, cfg, p)
    return sp


def run_cell(cfg, hid, factors, args, log):
    t0 = time.time()
    if args.mode == 'official':
        train = SPLITS['T']
        guard = SPLITS['A'] + SPLITS['B'] + SPLITS['C']
        test = SPLITS['D'] + SPLITS['E']
        default_start = 'coarse'
    else:
        train = SPLITS['A'] + SPLITS['B'] + SPLITS['C']
        guard = SPLITS['T']
        test = SPLITS['D'] + SPLITS['E']
        default_start = 'generalized'
    start = args.start or default_start
    params = load_params(cfg, hid, start)
    target_n = int(math.ceil(args.target * len(train)))
    log(f'{cfg}:{hid} [{args.mode}] start={start} train={len(train)} target={target_n}/{len(train)}')
    info = seed_info(cfg, train + test)
    thick = G.CFG_SPECS[cfg]['thick']
    out_dir = ROOT / args.out_dir if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
    report = {'cell': f'{cfg}:{hid}', 'mode': args.mode, 'start': start, 'target': args.target,
              'trainTotal': len(train), 'targetPasses': target_n, 'rounds': [], 'initial': {}}
    with G.EvalPool(cfg, hid, factors, workers=args.workers) as pool:
        rows = pool.eval([params], seeds=train)[0]
        initial_passes = passes(rows)
        report['initial'] = {'train': initial_passes, 'trainRate': round(initial_passes / len(train), 4),
                             'diagnosis': diagnose(rows, info)}
        log(f'  initial train {initial_passes}/{len(train)} ({initial_passes/len(train)*100:.1f}%)')
        for rnd in range(args.max_rounds):
            if passes(rows) >= target_n:
                log(f'  target reached ({passes(rows)}/{len(train)}); stop')
                break
            if args.mode == 'official':
                ops = []
                if not params.get('bucket_hold') and 'hold_global' in args.ops and not params.get('fine_phase'):
                    ops.append('hold_global')
                if params.get('fine_phase') is None and 'fine_phase' in args.ops:
                    ops.append('fine_phase')
                if params.get('bucket_hold') is None and 'hold_bucket' in args.ops and params.get('fine_phase') is None:
                    ops.append('hold_bucket')
                if not ops:
                    break
            else:
                ops = []
                if 'hold_bucket' in args.ops and not params.get('bucket_hold'):
                    ops.append('hold_bucket')
                if 'phase_sub' in args.ops:
                    ops.append('phase_sub')
                if 'hold_global' in args.ops and not params.get('bucket_hold'):
                    ops.append('hold_global')
                if not ops:
                    break
            improved_any = False
            for op in ops:
                if passes(rows) >= target_n:
                    break
                if op == 'hold_global':
                    newp, newrows, meta = op_hold_global(pool, params, train, info, log, args.hold_grid)
                elif op == 'hold_bucket':
                    newp, newrows, meta = op_hold_bucket(pool, params, train, info, log, radius=args.bucket_radius, holds_override=args.bucket_holds)
                elif op == 'fine_phase':
                    if args.mode != 'official':
                        continue
                    newp, newrows, meta = op_fine_phase(pool, cfg, params, rows, thick, log)
                elif op == 'phase_sub':
                    newp, newrows, meta = op_phase_sub(pool, params, train, info, log)
                else:
                    continue
                accepted = passes(newrows) > passes(rows)
                meta['accepted'] = accepted
                meta['before'] = passes(rows)
                meta['after'] = passes(newrows)
                report['rounds'].append(meta)
                if accepted:
                    params, rows = newp, newrows
                    improved_any = True
            if not improved_any:
                break
        final_train = passes(rows)
        report['final'] = {'train': final_train, 'trainRate': round(final_train / len(train), 4),
                           'targetMet': final_train >= target_n,
                           'diagnosis': diagnose(rows, info)}
        log(f'  final train {final_train}/{len(train)} ({final_train/len(train)*100:.1f}%) targetMet={final_train>=target_n}')
        if args.eval >= 1:
            grow = pool.eval([params], seeds=guard)[0]
            report['guard'] = {'passes': passes(grow), 'total': len(guard), 'rate': round(passes(grow) / len(guard), 4)}
            log(f'  guard {passes(grow)}/{len(guard)} ({passes(grow)/len(guard)*100:.1f}%)')
        if args.eval >= 2:
            trow = pool.eval([params], seeds=test)[0]
            report['test'] = {'passes': passes(trow), 'total': len(test), 'rate': round(passes(trow) / len(test), 4)}
            log(f'  test  {passes(trow)}/{len(test)} ({passes(trow)/len(test)*100:.1f}%)')
    if args.emit:
        sp = emit_and_verify(cfg, hid, params, out_dir, report['final'])
        report['script'] = str(sp.relative_to(ROOT))
        log(f'  emitted+verified {report["script"]}')
    report['selectedHold'] = int(params.get('hold', 6))
    report['bucketHold'] = params.get('bucket_hold')
    report['fineEntries'] = len(params.get('fine_phase') or {})
    report['elapsedSeconds'] = round(time.time() - t0, 1)
    report['params'] = params
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mode', choices=['official', 'generalize'], default='generalize')
    ap.add_argument('--cells', default='', help='comma list config:hand; default all 11 adapted cells')
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--target', type=float, default=0.8)
    ap.add_argument('--max-rounds', type=int, default=4)
    ap.add_argument('--start', choices=['coarse', 'checkpoint', 'generalized'], default='',
                    help='default: official->coarse(strips fine); generalize->generalized')
    ap.add_argument('--ops', default='', help='comma list of operators to allow; defaults per mode')
    ap.add_argument('--hold-grid', default='6,7,8,9,10,11,12,14')
    ap.add_argument('--bucket-radius', type=int, default=2)
    ap.add_argument('--bucket-holds', default='', help='explicit comma list of hold candidates for per-bucket search (overrides radius)')
    ap.add_argument('--eval', type=int, default=2, choices=[0, 1, 2],
                    help='0=no guard/test eval, 1=guard, 2=guard+test (report only)')
    ap.add_argument('--out-dir', default='runtime/policies/meta')
    ap.add_argument('--report', default='data/meta-loop-report.json')
    ap.add_argument('--log', default='data/meta-loop-log.jsonl')
    ap.add_argument('--no-emit', dest='emit', action='store_false')
    args = ap.parse_args()
    if not args.ops:
        args.ops = ('hold_global,fine_phase,hold_bucket' if args.mode == 'official'
                    else 'hold_bucket')
    args.ops = [x for x in args.ops.split(',') if x]
    args.hold_grid = [int(x) for x in args.hold_grid.split(',')]
    args.bucket_holds = [int(x) for x in args.bucket_holds.split(',')] if args.bucket_holds else None
    cells = [tuple(x.split(':')) for x in args.cells.split(',')] if args.cells else CELLS
    F = load_factors()
    report_path = Path(args.report) if Path(args.report).is_absolute() else ROOT / args.report
    log_path = Path(args.log) if Path(args.log).is_absolute() else ROOT / args.log
    report_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    out = {'generatedAt': time.strftime('%Y-%m-%dT%H:%M:%S'), 'mode': args.mode, 'target': args.target,
           'ops': args.ops, 'cells': {}}
    for cfg, hid in cells:
        def log(msg, _cfg=cfg, _hid=hid):
            print(msg, flush=True)
            with open(log_path, 'a') as f:
                f.write(json.dumps({'at': time.strftime('%Y-%m-%dT%H:%M:%S'), 'cell': f'{_cfg}:{_hid}',
                                    'mode': args.mode, 'msg': msg}, ensure_ascii=False) + '\n')
        rep = run_cell(cfg, hid, F[hid], args, log)
        out['cells'][rep['cell']] = rep
        if 'final' in rep:
            out.setdefault('summary', {})[rep['cell']] = {
                'train': rep['final']['train'], 'trainTotal': rep['trainTotal'],
                'targetMet': rep['final']['targetMet'],
                'guard': rep.get('guard'), 'test': rep.get('test'),
                'selectedHold': rep.get('selectedHold'), 'bucketHold': rep.get('bucketHold'),
            }
    out['elapsedSeconds'] = round(time.time() - t0, 1)
    report_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n')
    print(f'wrote {report_path}; elapsed {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
