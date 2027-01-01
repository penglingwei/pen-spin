#!/usr/bin/env python3
"""Generalization-oriented meta-script: select robust hold by multi-set validation.

The fixed-128-seed scripts in `runtime/policies/` use `_FINE_PHASE` to reach
92%-100% on the official training seeds, but hold-out seeds show that this
memorised phase table does not transfer (~41% average on new seeds; see
`docs/EXPERIMENTS.md` §12).  This script is the generalization counterpart
of `generate_hand_policies.py`:

  1. take the coarse part of each tuned checkpoint (`params` minus
     `fine_phase`) -- the part that transfers;
  2. scan a small grid of cycle lengths (`hold`) on *selection* seed ranges
     (default A=845358-845485, B=845486-845613 and C=845614-845741) and choose the hold that
     maximises total passes on the selection seeds (tie: keep the current
     hold);
  3. emit the resulting coarse scripts (no `_FINE_PHASE`) into
     `runtime/policies/generalized/`, verify model == emitted script;
  4. evaluate baseline vs selected holds on the test ranges
     (default D=845742-845869 and E=845870-845997) and write a report.

Usage:
  .runtime/venv/bin/python runtime/generalize_hands.py --workers 10
  .runtime/venv/bin/python runtime/generalize_hands.py --cells base:hand-5 --holds 8,9,10,11,12
"""
import argparse
import copy
import json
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


def parse_ranges(text):
    out = []
    for part in text.split(','):
        part = part.strip()
        if not part:
            continue
        a, b = part.split('-')
        out.extend(range(int(a), int(b) + 1))
    return out


def load_factors():
    rob = json.loads((ROOT / 'data' / 'robustness.json').read_text())
    return {h['id']: [float(f['factor']) for f in h['factors']] for h in rob['hands']}


def coarse_params(cfg, hid):
    ck = json.loads((ROOT / 'data' / 'hand-policies' / f'{cfg}__{hid}.json').read_text())
    p = copy.deepcopy(ck['params'])
    p.pop('fine_phase', None)
    return p, int(p.get('hold', 6))


def with_hold(p, hold):
    q = copy.deepcopy(p)
    q['hold'] = int(hold)
    q['holds'] = [int(hold)] * 8
    q.pop('fine_phase', None)
    return q


def eval_passes(pool, p, seeds):
    rows = pool.eval([p], seeds=seeds)[0]
    return sum(1 for r in rows if r[1]), sum(r[2] for r in rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--holds', default='6,7,8,9,10,11,12,14', help='hold candidates to scan (comma list)')
    ap.add_argument('--select-ranges', default='845358-845485;845486-845613;845614-845741', help='semicolon list of start-end ranges')
    ap.add_argument('--test-ranges', default='845742-845869;845870-845997', help='semicolon list of start-end ranges')
    ap.add_argument('--cells', default='', help='comma list config:hand; default all 11 non-hand-3 adapted cells')
    ap.add_argument('--out-dir', default='runtime/policies/generalized')
    ap.add_argument('--report', default='data/generalized.json')
    ap.add_argument('--no-emit', action='store_true', help='only evaluate/select, do not write scripts')
    args = ap.parse_args()

    cells = [tuple(x.split(':')) for x in args.cells.split(',')] if args.cells else CELLS
    sel_ranges = [r for r in args.select_ranges.split(';') if r]
    test_ranges = [r for r in args.test_ranges.split(';') if r]
    sel_sets = [parse_ranges(r) for r in sel_ranges]
    test_sets = [parse_ranges(r) for r in test_ranges]
    selection = [s for part in sel_sets for s in part]
    holds = [int(x) for x in args.holds.split(',')]
    F = load_factors()
    out_dir = Path(args.out_dir) if Path(args.out_dir).is_absolute() else ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = Path(args.report) if Path(args.report).is_absolute() else ROOT / args.report
    t0 = time.time()
    report = {'generatedAt': time.strftime('%Y-%m-%dT%H:%M:%S'), 'workers': args.workers,
              'holdCandidates': holds,
              'selectionRanges': sel_ranges, 'testRanges': test_ranges,
              'cells': {}}
    total = {'selection': {'base': 0, 'gen': 0}, 'test': {'base': 0, 'gen': 0}, 'n': 0}
    for cfg, hid in cells:
        p, cur_hold = coarse_params(cfg, hid)
        pooled = sorted(set(holds + [cur_hold]))
        with G.EvalPool(cfg, hid, F[hid], workers=args.workers) as pool:
            sel_rows = {}
            for h in pooled:
                passes, _turns = eval_passes(pool, with_hold(p, h), selection)
                sel_rows[h] = passes
            best = max(pooled, key=lambda h: (sel_rows[h], h == cur_hold, -abs(h - cur_hold), -h))
            base_sel = sel_rows[cur_hold]
            gen_sel = sel_rows[best]
            base_test, gen_test = [], []
            if best == cur_hold:
                for seeds in test_sets:
                    n, _ = eval_passes(pool, p, seeds)
                    base_test.append(n); gen_test.append(n)
            else:
                for seeds in test_sets:
                    n0, _ = eval_passes(pool, p, seeds)
                    n1, _ = eval_passes(pool, with_hold(p, best), seeds)
                    base_test.append(n0); gen_test.append(n1)
        rel = G.script_name(cfg, hid)
        out_path = out_dir / rel
        gen_p = with_hold(p, best)
        if not args.no_emit:
            base_raw, _bt = G._base_info(cfg)
            G.emit_script(cfg, hid, gen_p, {'passed': gen_sel, 'total': len(selection)}, base_raw, out_path)
            G.verify_script(out_path, cfg, gen_p)
        report['cells'][f'{cfg}:{hid}'] = {
            'currentHold': cur_hold, 'selectedHold': best,
            'selection': {'passes': sel_rows, 'base': base_sel, 'gen': gen_sel, 'total': len(selection)},
            'test': {'base': base_test, 'gen': gen_test, 'total': [len(s) for s in test_sets]},
            'script': str(out_path.relative_to(ROOT)),
        }
        ts_b = sum(base_test); ts_g = sum(gen_test)
        print(f'{cfg}:{hid} hold {cur_hold}->{best} | select {base_sel}->{gen_sel}/{len(selection)} | '
              f'test {ts_b}->{ts_g}/{sum(len(s) for s in test_sets)} | {time.time()-t0:.0f}s', flush=True)
        total['selection']['base'] += base_sel; total['selection']['gen'] += gen_sel
        total['test']['base'] += ts_b; total['test']['gen'] += ts_g
        total['n'] += 1
    sel_tot = len(selection) * total['n']
    test_tot = sum(len(s) for s in test_sets) * total['n']
    report['summary'] = {
        'selection': {'base': total['selection']['base'], 'gen': total['selection']['gen'], 'total': sel_tot,
                      'baseRate': round(total['selection']['base'] / sel_tot, 4),
                      'genRate': round(total['selection']['gen'] / sel_tot, 4)},
        'test': {'base': total['test']['base'], 'gen': total['test']['gen'], 'total': test_tot,
                 'baseRate': round(total['test']['base'] / test_tot, 4),
                 'genRate': round(total['test']['gen'] / test_tot, 4)},
        'testSets': [{'base': sum(report['cells'][f'{c}:{h}']['test']['base'][i] for c, h in cells),
                      'gen': sum(report['cells'][f'{c}:{h}']['test']['gen'][i] for c, h in cells),
                      'total': len(test_sets[i]) * len(cells)} for i in range(len(test_sets))],
        'elapsedSeconds': round(time.time() - t0, 1),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    s = report['summary']
    print(f"selection {s['selection']['base']}/{sel_tot} -> {s['selection']['gen']}/{sel_tot} "
          f"({s['selection']['baseRate']*100:.1f}% -> {s['selection']['genRate']*100:.1f}%)", flush=True)
    print(f"test      {s['test']['base']}/{test_tot} -> {s['test']['gen']}/{test_tot} "
          f"({s['test']['baseRate']*100:.1f}% -> {s['test']['genRate']*100:.1f}%)", flush=True)
    def _rel(x):
        try:
            return str(x.relative_to(ROOT))
        except ValueError:
            return str(x)
    print(f"wrote {_rel(report_path)} and scripts to {_rel(out_dir)}; "
          f"{time.time()-t0:.0f}s", flush=True)


if __name__ == '__main__':
    main()
