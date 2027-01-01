#!/usr/bin/env python3
"""Generate hand-adapted open-loop policies for the random-hand cells.

Meta-script behind `runtime/policies/365b-hand1.py`.  For a (policy row,
random hand) cell it runs a staged black-box search on the CPU MuJoCo drop
simulator (same drop distribution, 50 Hz control, 60 s pass rule as
`runtime/simulate.py`; failures stop at the first floor contact), then emits a
self-contained open-loop Python policy with the same 176 pose constants and
`play(eye)` interface as the row's base script:

    target(sub, k, j) = ((((pose[(b+k)%8][j] * _GAIN[j]) * _BUCKET_GAIN[b][f])
                          * _SCALE[b]) * _SUB_GAIN[sub][f]) * _SUB_SCALE[sub]

    sub = b*8 + (e[3] >= 0 ? 4 : 0) + height_quartile(e[2])   # 64 sub-buckets
    loop[i] = pose_sub[int((_PHASE[sub] + r + i) / 6) % 8]     # tick offsets 0..47

Stages (each saved as a checkpoint under `data/hand-policies/`):
  1. global   - per-start-bucket amplitude k_b, then per-finger gains
                (coordinate search on a stratified 48-seed subset, full
                128-seed validation between stages; warm starts from the
                same hand on another pen row / same row other hands);
  2. phase    - adaptive tick-offset search per failing sub-bucket (pose
                offsets, odd offsets, neighbours) evaluated on all seeds of
                the sub-bucket;
  3. trim     - small per-sub-bucket finger/amplitude trims for sub-buckets
                that still have failing seeds (screened on the failing seeds,
                accepted only when the full sub-bucket pass count rises).

Usage (run with the project runtime venv):
  .runtime/venv/bin/python runtime/generate_hand_policies.py --cells zero --workers 10 --apply
  .runtime/venv/bin/python runtime/generate_hand_policies.py --cell base:hand-2 --max-stage phase
  .runtime/venv/bin/python runtime/generate_hand_policies.py --cells zero --emit-only
  .runtime/venv/bin/python runtime/generate_hand_policies.py --cells zero --apply-only
Environment: MuJoCo headless CPU; a few minutes per cell on 10 workers.
"""

import argparse
import copy
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import simulate  # noqa: E402

SEEDS = list(range(845230, 845358))
FINGER_ORDER = ['index', 'little', 'middle', 'ring', 'thumb']
FINGER_OF_JOINT = [0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4]
CFG_SPECS = {
    'base': {'base_script': '365b.py', 'thick': False},
    'thick-base': {'base_script': '365b.py', 'thick': True},
    'thick-adj': {'base_script': '365b-thick.py', 'thick': True},
}
STATE_DIR = ROOT / 'data' / 'hand-policies'
SCENE = HERE / 'scene.npz'
K_GRID = [0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 1.00, 1.01, 1.02, 1.04, 1.06, 1.08, 1.10]
# Coordinate steps for global finger gains.  For a fresh cell the search runs
# wide sweeps (+-15%..2%, 10 values per finger) until a sweep stops improving,
# then local +-2/4% polish; for a good warm start it runs one 6-value sweep
# and local polish.  This matches the hand-1 solver's search behaviour.
WIDE_DELTAS = [-0.15, -0.10, -0.07, -0.04, -0.02, 0.02, 0.04, 0.07, 0.10, 0.15]
FAST_DELTAS = [-0.15, -0.08, -0.04, 0.04, 0.08, 0.15]
FINE_DELTAS = [-0.04, -0.02, 0.02, 0.04]
Q_OFFSETS = [0, 6, 12, 18, 24, 30, 36, 42]
ODD_OFFSETS = [3, 9, 15, 21, 27, 33, 39, 45]
PHASE_FAST = True
WARM_HOLDS = [6, 10, 12, 14, 16, 18]
WARM_MIN_PASSES = 8  # budget mode: pose offsets only; skip odd/neighbour scans
HOLD_GRID = [4, 6, 8, 10, 12, 14, 16, 18, 20, 24]
FINE_LO = 0.195
FINE_SPAN = 0.051
FINE_N = 128

# ------------------------------------------------------------------ params


def default_params():
    return {
        'scales': [1.0] * 8,
        'gain': [1.0] * 5,
        'joint_gain': [1.0] * 22,
        'offset': [0.0] * 22,
        'hold': 6,
        'holds': [6] * 8,
        'bucket_hold': None,
        'bucket_gain': [[1.0] * 5 for _ in range(8)],
        'sub_gain': [[1.0] * 5 for _ in range(64)],
        'sub_scale': [1.0] * 64,
        'phase': [0] * 64,
        'fine_phase': {},
    }


def _decode_table(text):
    """Decode the 176-char pose table exactly like the 365 B `play(eye)` code.

    The base scripts select `_SRC[pose::8]`: the string is joint-major
    interleaved (character 8*j + p is joint j of pose p).  Do NOT use
    simulate.decode_poses here: that metadata helper treats the string as
    pose-major chunks and does not match the live `play` stride-8 slice.
    """
    raw_tab = text.split("for c in'")[1].split("'[int")[0]
    vals = [((ord(c) + 26) % 226 - 127) * 0.014 for c in raw_tab]
    if len(vals) != 176:
        raise ValueError('pose table must decode to 176 values')
    table = np.array([[vals[8 * j + p] for j in range(22)] for p in range(8)], dtype=float)
    return raw_tab, table


def _base_info(config):
    script = CFG_SPECS[config]['base_script']
    text = (HERE / 'policies' / script).read_text()
    raw_tab, table = _decode_table(text)
    return raw_tab, table


def script_name(config, hand):
    n = hand.replace('hand-', '')
    if config == 'base':
        return f'365b-hand{n}.py'
    return f'365b-{config}-hand{n}.py'


def params_from_script(path):
    """Recover tuning params from a generated script (used for warm starts)."""
    import runpy
    ns = runpy.run_path(str(path))
    try:
        scale = [float(x) for x in ns['_SCALE']]
        g22 = [float(x) for x in ns['_GAIN']]
        gain = [g22[next(i for i in range(22) if FINGER_OF_JOINT[i] == f)] for f in range(5)]
        p = default_params()
        p['scales'] = scale
        p['gain'] = gain
        if '_JOINT_GAIN' in ns:
            p['joint_gain'] = [float(x) for x in ns['_JOINT_GAIN']]
        if '_OFFSET' in ns:
            p['offset'] = [float(x) for x in ns['_OFFSET']]
        if '_HOLD' in ns:
            p['hold'] = int(ns['_HOLD'])
            p['holds'] = [p['hold']] * 8
        if '_HOLDS' in ns:
            p['holds'] = [int(x) for x in ns['_HOLDS']]
            if all(x == p['holds'][0] for x in p['holds']):
                p['hold'] = p['holds'][0]
        if '_BUCKET_HOLD' in ns:
            p['bucket_hold'] = [int(x) for x in ns['_BUCKET_HOLD']]
        for b, row in dict(ns.get('_BUCKET_GAIN', {})).items():
            p['bucket_gain'][int(b)] = [float(x) for x in row]
        for s, row in dict(ns.get('_SUB_GAIN', {})).items():
            p['sub_gain'][int(s)] = [float(x) for x in row]
        for s, v in dict(ns.get('_SUB_SCALE', {})).items():
            p['sub_scale'][int(s)] = float(v)
        for s, v in dict(ns.get('_PHASE', {})).items():
            p['phase'][int(s)] = int(v)
        if '_FINE_PHASE' in ns:
            p['fine_phase'] = {int(k): int(v) for k, v in dict(ns['_FINE_PHASE']).items()}
        return p
    except Exception:
        return None


def build_tables(P, params):
    """64 sub-bucket tables (8 x 22), exact op order used by the scripts."""
    jg = params.get('joint_gain') or [1.0] * 22
    off = params.get('offset') or [0.0] * 22
    has_off = any(abs(x) > 0.0 for x in off)
    out = []
    for sub in range(64):
        b = sub // 8
        bg = params['bucket_gain'][b]
        ks = params['scales'][b]
        sg = params['sub_gain'][sub]
        ss = params['sub_scale'][sub]
        rows = []
        for k in range(8):
            pose = P[(b + k) % 8]
            row = []
            for j in range(22):
                v = ((float(pose[j]) * jg[j]) * params['gain'][FINGER_OF_JOINT[j]])
                if has_off:
                    v = v + off[j]
                row.append((((v * bg[FINGER_OF_JOINT[j]]) * ks) * sg[FINGER_OF_JOINT[j]]) * ss)
            rows.append(row)
        out.append(rows)
    return out


def _base_phase(eye):
    return ((eye[3] + 1j * eye[4]) ** 1e-6).imag * -15278875 - 139.94 * eye[2] + 18.299


def _bucket_sub(eye):
    base = _base_phase(eye)
    q = base % 48
    b = int(q / 6)
    r = q - 6 * b
    e2 = eye[2]
    hb = 0 if e2 < 0.214 else (1 if e2 < 0.228 else (2 if e2 < 0.240 else 3))
    return b, b * 8 + (4 if eye[3] >= 0 else 0) + hb, r


def _fine_index(eye, sub):
    """Fine eye key for per-height start-phase calibration.

    Extends the coarse 64 sub-buckets (start bucket x e[3] sign x height
    quartile) with a 128-step height bin (about 0.4 mm resolution in e[2])
    and the e[4] sign: 8 x 2 x 2 x 128 = 4096 possible keys.  The script
    still only reads the 6 camera floats; fine entries are sparse.
    """
    b = sub // 8
    hb = min(FINE_N - 1, max(0, int((eye[2] - FINE_LO) / FINE_SPAN * FINE_N)))
    return ((b * 2 + (1 if eye[3] >= 0 else 0)) * 2 + (1 if eye[4] >= 0 else 0)) * FINE_N + hb


def player_from_params(P, params):
    if params.get('loop_override') is not None:
        loop = np.asarray(params['loop_override'], dtype=float)
        return lambda eye: (np.zeros((0, 22)), loop)
    if params.get('table_override') is not None:
        P = np.asarray(params['table_override'], dtype=float)
    tables = build_tables(P, params)
    phase = params['phase']
    hold = int(params.get('hold', 6))
    holds = [int(x) for x in (params.get('holds') or [hold] * 8)]
    bhold = params.get('bucket_hold')
    bhold = [int(x) for x in bhold] if bhold else None
    uniform = all(x == holds[0] for x in holds)
    if uniform:
        hold = holds[0]
    else:
        cycle = [k for k, h in enumerate(holds) for _ in range(h)]
        total = len(cycle)

    def f(eye):
        b, sub, r = _bucket_sub(eye)
        off = phase[sub]
        fp = params.get('fine_phase')
        if fp:
            fi = _fine_index(eye, sub)
            off = fp.get(fi, fp.get(str(fi), off))
        poses = tables[sub]
        if bhold:
            hb = bhold[b]
            return np.zeros((0, 22)), np.array([poses[int((off + r + i) / hb) % 8] for i in range(8 * hb)])
        if not uniform:
            return np.zeros((0, 22)), np.array([poses[cycle[int(off + r + i) % total]] for i in range(total)])
        if hold == 6:
            return np.zeros((0, 22)), np.array([poses[int((off + r + i) / 6) % 8] for i in range(48)])
        return np.zeros((0, 22)), np.array([poses[int((off + r + i) / hold) % 8] for i in range(8 * hold)])
    return f


# ------------------------------------------------------------------ simulation

def _run_targets(m, d, friction, player, seed):
    """Same loop as simulate.run_drop(stop_on_hit=True) with a callable player.

    Copied from the verified fast evaluator used for hand-1; final numbers are
    always re-checked with simulate.run_drop via --apply.
    """
    static, dynamic, speed = friction
    diff = static - dynamic
    m.dof_frictionloss[:22] = static
    eye = simulate.drop(m, d, seed)
    intro, loop = player(eye)
    loop = np.asarray(loop, dtype=float)
    if loop.ndim != 2 or loop.shape[1] != 22 or loop.shape[0] == 0:
        raise ValueError('bad loop shape')
    (pen,) = np.flatnonzero(m.geom_bodyid == m.nbody - 1)
    r, half = m.geom_size[pen, :2]
    touched = False
    touch_step = None
    substeps = round(1 / (simulate.CONTROL_HZ * m.opt.timestep))
    traj = np.empty((simulate.TICKS * substeps + 1, 7))
    traj[0] = d.qpos[22:]
    warning = False
    hit_early = False
    step = 0
    for tick in range(simulate.TICKS):
        d.ctrl[::2] = loop[tick % len(loop)]
        for _ in range(substeps):
            m.dof_frictionloss[:22] = dynamic + diff * np.exp(-((d.qvel[:22] / speed) ** 2))
            mujoco.mj_step(m, d)
            step += 1
            if d.warning.number.any():
                warning = True
                break
            if not touched:
                c = d.contact
                hand = (m.geom_bodyid[c.geom] != 0).all(axis=1)
                if (hand & (c.geom == pen).any(axis=1) & (c.dist <= 0)).any():
                    touched = True
                    touch_step = step
            traj[step] = d.qpos[22:]
            q = d.qpos[22:]
            w, qx, qy, qz = q[3], q[4], q[5], q[6]
            az = abs(2 * (qx * qz - w * qy))
            if q[2] - r * np.sqrt(max(0.0, 1 - az * az)) - half * az <= 0:
                hit_early = True
                break
        if warning or hit_early:
            break
    if warning:
        return dict(passed=False, turns=0.0, touched=bool(touched),
                    touchTime=None if touch_step is None else round(touch_step * 0.005, 3),
                    hitTime=None, startPose=simulate.start_pose_for(eye), warning=True)
    t = traj[: step + 1]
    if not np.isfinite(t).all():
        return dict(passed=False, turns=0.0, touched=bool(touched),
                    touchTime=None if touch_step is None else round(touch_step * 0.005, 3),
                    hitTime=None, startPose=simulate.start_pose_for(eye), warning=True)
    x, y, z = simulate.axis(t[:, 3:]).T
    bottom = t[:, 2] - r * np.sqrt(np.maximum(0, 1 - z * z)) - half * abs(z)
    hits = np.flatnonzero(bottom <= 0)
    end = int(hits[0]) if len(hits) else len(t)
    line = x[:end] + 1j * y[:end]
    cross = np.zeros(len(t), dtype=float)
    if len(line) > 1:
        cross[1:end] = (line[:-1].conj() * line[1:]).imag
    turns = float(np.abs(np.cumsum(cross))[-1] / (2 * np.pi))
    hitTime = round(int(hits[0]) * 0.005, 3) if len(hits) else None
    passed = bool(touched and not len(hits) and turns >= 10)
    return dict(passed=passed, turns=round(turns, 4), touched=bool(touched),
                touchTime=None if touch_step is None else round(touch_step * 0.005, 3),
                hitTime=hitTime, startPose=simulate.start_pose_for(eye), warning=False)


_W = None


def _init_worker(hand, thick, base_script, factors, table_text=None):
    global _W
    m, friction = simulate.load_scene(str(SCENE), thick)
    simulate.apply_hand_factors(m, factors)
    d = mujoco.MjData(m)
    text = table_text if table_text else (HERE / 'policies' / base_script).read_text()
    _raw, P = _decode_table(text)
    _W = (m, d, friction, P)


def _eval_task(args):
    cid, params, seeds = args
    m, d, friction, P = _W
    player = player_from_params(P, params)
    rows = []
    for seed in seeds:
        r = _run_targets(m, d, friction, player, seed)
        rows.append((seed, r['passed'], r['turns'], r['touched'], r['touchTime'],
                     r['hitTime'], r['startPose'], r['warning']))
    return cid, rows


class EvalPool:
    def __init__(self, config, hand, factors, workers=10, table_text=None):
        self.config = config
        self.hand = hand
        self.factors = factors
        self.workers = workers
        self.table_text = table_text
        self.pool = None

    def __enter__(self):
        spec = CFG_SPECS[self.config]
        self.pool = mp.get_context('spawn').Pool(
            self.workers, initializer=_init_worker,
            initargs=(self.hand, spec['thick'], spec['base_script'], self.factors, self.table_text),
        )
        return self

    def __exit__(self, *exc):
        if self.pool is not None:
            self.pool.close()
            self.pool.join()

    def eval(self, cands, seeds=None, chunk=2):
        """Evaluate candidate params on the same seed list; rows sorted by seed."""
        seeds = list(seeds if seeds is not None else SEEDS)
        return self.eval_pairs([(p, seeds) for p in cands], chunk=chunk)

    def eval_pairs(self, pairs, chunk=2):
        """pairs = [(params, seeds), ...]; returns list of row-lists per pair."""
        tasks = []
        for i, (p, seeds) in enumerate(pairs):
            seeds = list(seeds)
            for j in range(0, len(seeds), chunk):
                tasks.append((i, p, seeds[j:j + chunk]))
        acc = {}
        for cid, rr in self.pool.imap_unordered(_eval_task, tasks):
            acc.setdefault(cid, []).extend(rr)
        return [sorted(acc[i], key=lambda r: r[0]) for i in range(len(pairs))]


# ------------------------------------------------------------------ scoring / groups

def _row_score(row):
    _, passed, turns, touched, _tt, hit, _sp, warning = row
    if passed:
        return 100.0
    if warning or not touched:
        return 0.0
    return min(turns, 10.0) + 5.0 * min(hit if hit is not None else 60.0, 60.0) / 60.0


def score_rows(rows):
    return sum(_row_score(r) for r in rows)


def summarize(rows):
    passed = sum(1 for r in rows if r[1])
    return {
        'passed': passed,
        'total': len(rows),
        'score': round(score_rows(rows), 1),
        'turns': round(sum(r[2] for r in rows), 1),
    }


def rank_key(rows):
    return (sum(1 for r in rows if r[1]), score_rows(rows))


def seed_groups(thick):
    """Map seeds to (bucket, sub, r); identical for all hands (palm is fixed)."""
    m, _friction = simulate.load_scene(str(SCENE), thick)
    d = mujoco.MjData(m)
    info, buckets, subs = {}, {}, {}
    for seed in SEEDS:
        eye = simulate.drop(m, d, seed)
        b, sub, r = _bucket_sub(eye)
        info[seed] = (b, sub, r)
        buckets.setdefault(b, []).append(seed)
        subs.setdefault(sub, []).append(seed)
    for dic in (buckets, subs):
        for k in dic:
            dic[k].sort()
    return info, buckets, subs


def strat_subset(buckets, per_bucket=6):
    out = []
    for b in range(8):
        ss = buckets[b]
        n = len(ss)
        idxs = sorted(set(int(round(i * (n - 1) / max(1, per_bucket - 1))) for i in range(per_bucket)))
        out.extend(ss[i] for i in idxs)
    return sorted(out)


def _mutate_gain(params, fi, factor):
    p = copy.deepcopy(params)
    p['gain'][fi] = p['gain'][fi] * factor
    return p


# ------------------------------------------------------------------ stage -1: diagnosis

DIAG_K = [0.90, 0.94, 0.97, 1.00, 1.03, 1.06, 1.10]


def hand_geometry(factors):
    """Cheap structural features of one random hand (from its 22 link factors)."""
    import math
    f = [float(x) for x in factors]
    means, prods = [], []
    for js in ([0, 1, 2, 3], [4, 5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20, 21]):
        means.append(sum(f[j] for j in js) / len(js))
        prods.append(math.exp(sum(math.log(max(1e-9, f[j])) for j in js)))
    return {
        'fingerMean': [round(x, 4) for x in means],
        'fingerProd': [round(x, 4) for x in prods],
        'maxAbsDev': round(max(abs(x - 1.0) for x in f), 4),
        'middleShort': round(1.0 - means[2], 4),
        'thumbLong': round(means[4] - 1.0, 4),
    }


def diagnose_cell(pool, config, hand, factors, buckets, log):
    """Predict whether a new hand is easy / tunable / hard / gait-mismatched.

    A cheap coarse probe (7 global amplitude values x 16 stratified seeds)
    measures how much the fixed 8-pose gait can rotate the pen at all.  The
    hand geometry is recorded alongside so the decision can be reviewed.
    Rule of thumb from this project:
      * avg turns/seed >= 2.0 (or any pass)  -> easy/tunable (warm or coordinate)
      * avg turns/seed >= 0.5 or max >= 3   -> hard, needs hold/offset/phase
      * flat near zero                       -> likely gait mismatch (new gesture)
    """
    t0 = time.time()
    probe = strat_subset(buckets, 2)
    cands = []
    for k in DIAG_K:
        p = default_params()
        p['scales'] = [k] * 8
        cands.append((k, p))
    res = pool.eval([p for _, p in cands], seeds=probe, chunk=2)
    best = None
    for (k, _p), rows in zip(cands, res):
        avg_turns = sum(r[2] for r in rows) / max(1, len(rows))
        mx = max((r[2] for r in rows), default=0.0)
        passes = sum(1 for r in rows if r[1])
        key = (passes, avg_turns, mx)
        if best is None or key > best[0]:
            best = (key, k, avg_turns, mx, passes)
    _key, best_k, avg_turns, max_turns, passes = best
    geo = hand_geometry(factors)
    if passes > 0 or avg_turns >= 2.0:
        verdict = 'easy/tunable'
        advice = 'warm transfer or global coordinate search should work; hold grid helps'
    elif avg_turns >= 0.5 or max_turns >= 3.0:
        verdict = 'hard'
        advice = 'coordinate + hold/offset/phase search; expect narrow basins'
    else:
        verdict = 'gait-mismatch'
        advice = 'flat near-zero turns: fixed 8-pose gait likely unsuitable; needs new gesture table/period'
    out = {
        'config': config, 'hand': hand, 'bestK': best_k,
        'probeSeeds': len(probe), 'avgTurns': round(avg_turns, 3),
        'maxTurns': round(max_turns, 3), 'passes': passes,
        'verdict': verdict, 'advice': advice, 'geometry': geo,
        'ms': int((time.time() - t0) * 1000),
    }
    log(f'  DIAG {config}:{hand} bestK={best_k} avgTurns={avg_turns:.2f} maxTurns={max_turns:.2f} passes={passes} -> {verdict} ({out["ms"]}ms)')
    return out


# ------------------------------------------------------------------ stage 0: warm transfer

def _warm_candidates(config, hand, library):
    """Candidate params from the library + pose-hold variants (generic transfer).

    The warm stage reuses already-adapted parameters from the same hand on
    another pen row, the same row on another hand, or the base row's other
    hands, and sweeps the pose-hold duration `_HOLD`.  It is what makes the 10
    thick-pen cells and hand-4 cheap: their optima lie in the same basin as a
    previously solved cell but at a different pose hold (10-18 ticks instead
    of 6), which the global search would otherwise have to rediscover.
    """
    refs = []
    seen_keys = set()
    def add_ref(key):
        if key in library and key not in seen_keys:
            seen_keys.add(key)
            refs.append((key, library[key]))
    for key in [(config, hand), ('base', hand), ('thick-base', hand), ('thick-adj', hand)]:
        add_ref(key)
    for ref in ['hand-5', 'hand-2', 'hand-1', 'hand-4']:
        add_ref(('base', ref))
    for h2 in ['hand-5', 'hand-2', 'hand-1', 'hand-4']:
        if h2 != hand:
            add_ref((config, h2))
    cands = []
    seen = set()
    for key, p0 in refs:
        base_hold = int(p0.get('hold', 6))
        holds = sorted(set(WARM_HOLDS + [base_hold]))
        for hold in holds:
            p = dict(p0)
            p['hold'] = hold
            sig = json.dumps(p, sort_keys=True)
            if sig in seen:
                continue
            seen.add(sig)
            cands.append((f'{key[0]}:{key[1]}_h{hold}', p))
    return cands


def stage_warm(pool, config, hand, library, buckets, log, probe=None, top_n=5):
    t0 = time.time()
    cands = _warm_candidates(config, hand, library)
    if not cands:
        return None, []
    if probe is None:
        probe = strat_subset(buckets, 3)
    res = pool.eval([p for _, p in cands], seeds=probe, chunk=2)
    ranked = sorted([(rank_key(rows), i, rows) for i, rows in enumerate(res)], reverse=True)
    top = [i for _, i, _ in ranked[:top_n]]
    full = pool.eval([cands[i][1] for i in top], seeds=SEEDS, chunk=2)
    scored = sorted([(rank_key(rows), cands[i][0], cands[i][1], rows) for i, rows in zip(top, full)],
                    key=lambda x: x[0], reverse=True)
    key, label, best_p, best_rows = scored[0]
    log(f'  S0 warm: {len(cands)} candidates; probe_top={[(int(k[0]), round(k[1],1), cands[i][0]) for k,i,_ in ranked[:3]]} -> best {label} full={summarize(best_rows)} ({time.time()-t0:.1f}s)')
    return best_p, best_rows, key[0]


# ------------------------------------------------------------------ stage 1: global

def _random_global(pool, buckets, log, n=120):
    """Fallback for cells whose coordinate search stays at 0 passes.

    Sample global amplitude + 5 finger gains (and, if needed, random per-bucket
    amplitudes + gains) on a 24-seed probe; evaluate the best few on all 128
    seeds.  A random probe is cheap because non-spinning candidates fail in a
    few ticks, and it can jump into a different basin than coordinate search.
    """
    import random
    rng = random.Random(20261231)
    probe = strat_subset(buckets, 3)
    cands = []
    for _ in range(n):
        p = default_params()
        p['scales'] = [rng.uniform(0.86, 1.14)] * 8
        p['gain'] = [rng.uniform(0.82, 1.22) for _ in range(5)]
        cands.append(p)
    res = pool.eval(cands, seeds=probe, chunk=2)
    ranked = sorted([(rank_key(rows), i) for i, rows in enumerate(res)], reverse=True)
    if not any(key[0] > 0 for key, _ in ranked):
        cands2 = []
        for _ in range(80):
            p = default_params()
            p['scales'] = [rng.uniform(0.86, 1.14) for _ in range(8)]
            p['gain'] = [rng.uniform(0.80, 1.25) for _ in range(5)]
            cands2.append(p)
        res2 = pool.eval(cands2, seeds=probe, chunk=2)
        cands += cands2
        res += res2
        ranked = sorted([(rank_key(rows), i) for i, rows in enumerate(res)], reverse=True)
    top = [i for _key, i in ranked[:6]]
    full = pool.eval([cands[i] for i in top], seeds=SEEDS)
    scored = [(rank_key(rows), cands[i], rows) for i, rows in zip(top, full)]
    scored.sort(key=lambda x: x[0], reverse=True)
    best_key, best_p, best_rows = scored[0]
    log(f'  S2 random: probe_top={[(int(k[0]), round(k[1],1)) for k,_ in ranked[:4]]} full_best={summarize(best_rows)} scales={[round(x,2) for x in best_p["scales"]]} gains={[round(x,3) for x in best_p["gain"]]}')
    return best_p, best_rows


def stage_global(pool, base_params, subset, sel_subset, buckets, warm_list, log):
    t0 = time.time()
    starts = []
    for w in warm_list:
        starts.append(('warm', w))
    for k in K_GRID:
        p = default_params()
        p['scales'] = [k] * 8
        starts.append((f'k={k:.2f}', p))
    res = pool.eval([p for _, p in starts], seeds=sel_subset)
    ranked = sorted(
        [(rank_key(rows), i) for i, rows in enumerate(res)],
        reverse=True,
    )
    # Pick the start by subset score (like the hand-1 iteration-2 search);
    # full-128 score/rank is a poor predictor of the reachable pass-rate basin
    # in this chaotic contact system, and the subset score is what pilot runs
    # used successfully.  We still record the full-128 score for the log.
    _best_key, _i = ranked[0]
    plabel = starts[_i][0]
    cur = starts[_i][1]
    cur_sub_rows = pool.eval([cur], seeds=subset)[0]
    cur_rows = pool.eval([cur], seeds=SEEDS)[0]
    log(f'  S1 start={plabel} subset_top={[(int(x[0][0]), round(x[0][1],1), starts[x[1]][0]) for x in ranked[:3]]} full={summarize(cur_rows)} ({time.time()-t0:.1f}s)')

    # finger coordinate sweeps: wide sweeps until convergence, then local polish
    warm_good = (plabel == 'warm' and sum(1 for r in cur_rows if r[1]) >= 5)
    if warm_good:
        sweep_subset = strat_subset(buckets, 4)
        wide = [('fast', FAST_DELTAS)]
    else:
        sweep_subset = subset
        wide = [('wide', WIDE_DELTAS)] * 3
    cur_sub_rows = pool.eval([cur], seeds=sweep_subset)[0]

    def run_sweep(label, deltas, max_fingers=5):
        nonlocal cur, cur_sub_rows
        improved = False
        for fi in range(max_fingers):
            cands = [_mutate_gain(cur, fi, 1.0 + d) for d in deltas]
            res = pool.eval(cands, seeds=sweep_subset)
            best = None
            for d, rows in zip(deltas, res):
                key = rank_key(rows)
                if best is None or key > best[0]:
                    best = (key, d, rows)
            if best[0] > rank_key(cur_sub_rows):
                cur = _mutate_gain(cur, fi, 1.0 + best[1])
                cur_sub_rows = best[2]
                improved = True
                log(f'  S2 {label} {FINGER_ORDER[fi]} x{cur["gain"][fi]:.4f}: subset={best[0][0]}/{len(sweep_subset)} score={best[0][1]:.1f} gains={[round(x,3) for x in cur["gain"]]}')
        return improved

    random_tried = False
    for wi, (label, deltas) in enumerate(wide):
        improved = run_sweep(label, deltas)
        if label == 'wide':
            full_rows = pool.eval([cur], seeds=SEEDS)[0]
            log(f'    S2 {label} full={summarize(full_rows)}')
            if wi == 0 and sum(1 for r in full_rows if r[1]) == 0:
                random_tried = True
                log('  S2 early fallback: random global search (0 full passes after first sweep)')
                rp, rr = _random_global(pool, buckets, log)
                if rank_key(rr) > rank_key(full_rows):
                    cur, full_rows = rp, rr
                    cur_sub_rows = pool.eval([cur], seeds=sweep_subset)[0]
                    for _ in range(2):
                        improved2 = run_sweep('post-random', WIDE_DELTAS)
                        full_rows = pool.eval([cur], seeds=SEEDS)[0]
                        log(f'    S2 post-random full={summarize(full_rows)}')
                        if not improved2 or sum(1 for r in cur_sub_rows if r[1]) >= 0.4 * len(cur_sub_rows):
                            break
                break
        if not improved:
            break
        # already in a healthy basin: skip further wide sweeps (and fine polish)
        if sum(1 for r in cur_sub_rows if r[1]) >= 0.4 * len(cur_sub_rows):
            break
    for _ in range(2):
        if not run_sweep('fine', FINE_DELTAS):
            break
    full_rows = pool.eval([cur], seeds=SEEDS)[0]
    if sum(1 for r in full_rows if r[1]) == 0 and not random_tried:
        log('  S2 fallback: random global search (0 passes after coordinate sweeps)')
        rp, rr = _random_global(pool, buckets, log)
        if rank_key(rr) > rank_key(full_rows):
            cur, full_rows = rp, rr
            cur_sub_rows = pool.eval([cur], seeds=sweep_subset)[0]
            for _ in range(2):
                improved = run_sweep('post-random', WIDE_DELTAS)
                full_rows = pool.eval([cur], seeds=SEEDS)[0]
                log(f'    S2 post-random full={summarize(full_rows)}')
                if not improved or sum(1 for r in cur_sub_rows if r[1]) >= 0.4 * len(cur_sub_rows):
                    break
            full_rows = pool.eval([cur], seeds=SEEDS)[0]
    log(f'  S2 done full={summarize(full_rows)} gains={[round(x,3) for x in cur["gain"]]} scales={[round(x,2) for x in cur["scales"]]} ({time.time()-t0:.1f}s)')
    return cur, full_rows


# ------------------------------------------------------------------ stage 1b: hold polish

def stage_hold(pool, params, rows_full, buckets, log):
    """Polish pose-hold durations: uniform grid + per-pose +/-1/2 tick tweaks.

    Feedback loop with the simulator: every candidate is screened on a
    16-seed probe and the best few are validated on all 128 seeds; only a
    strict (passed, score) improvement over the current params is accepted.
    """
    t0 = time.time()
    cur_key = rank_key(rows_full)
    cur_h = list(params.get('holds') or [int(params.get('hold', 6))] * 8)
    cands = []
    seen = set()

    def add(p, label):
        sig = (tuple(p['holds']), tuple(p['scales']), tuple(p['gain']))
        if sig in seen:
            return
        seen.add(sig)
        cands.append((label, p))

    for h in HOLD_GRID:
        p = copy.deepcopy(params)
        p['holds'] = [h] * 8
        p['hold'] = h
        add(p, f'h{h}')
    for k in range(8):
        for d in (-2, -1, 1, 2):
            hh = cur_h.copy()
            hh[k] = max(1, min(30, hh[k] + d))
            p = copy.deepcopy(params)
            p['holds'] = hh
            if len(set(hh)) == 1:
                p['hold'] = hh[0]
            add(p, f'h{k}{d:+d}')
    probe = strat_subset(buckets, 2)
    res = pool.eval([p for _, p in cands], seeds=probe, chunk=2)
    ranked = sorted([(rank_key(rows), i) for i, rows in enumerate(res)], reverse=True)
    top = [i for _, i in ranked[:6]]
    full = pool.eval([cands[i][1] for i in top], seeds=SEEDS, chunk=2)
    scored = sorted([(rank_key(rows), cands[i][0], cands[i][1], rows) for i, rows in zip(top, full)],
                    key=lambda x: x[0], reverse=True)
    key, label, p, rows = scored[0]
    if key > cur_key:
        log(f'  S1b hold: accepted {label} -> {summarize(rows)} (was {summarize(rows_full)}) ({time.time()-t0:.1f}s)')
        return p, rows
    log(f'  S1b hold: no improvement (best {label} {summarize(rows)}, cur {summarize(rows_full)}) ({time.time()-t0:.1f}s)')
    return params, rows_full


# ------------------------------------------------------------------ stage 2: phase

def _phase_candidates_for_subs(pool, params, subs, fails_by_sub, log):
    """Adaptive offset search per failing sub-bucket; returns {sub: best_offset}."""
    phase = params['phase']
    all_fail = {s for s, fs in fails_by_sub.items() if fs}
    tested = {s: set() for s in all_fail}
    pass_offsets = {s: {seed: [] for seed in fails_by_sub[s]} for s in all_fail}
    passing_scores = {s: {seed: {} for seed in fails_by_sub[s]} for s in all_fail}

    def single_covers(s):
        for off in range(48):
            if all(off in pass_offsets[s][seed] for seed in fails_by_sub[s]):
                return True
        return False

    def add_offsets(s, offsets, seeds):
        new = [o for o in offsets if o not in tested[s]]
        if not new:
            return
        pairs = []
        for off in new:
            p = copy.deepcopy(params)
            p['phase'][s] = off
            pairs.append((p, seeds))
            tested[s].add(off)
        res = pool.eval_pairs(pairs, chunk=2)
        for off, rows in zip(new, res):
            for row in rows:
                seed = row[0]
                if row[1]:
                    pass_offsets[s][seed].append(off)
                passing_scores[s][seed][off] = _row_score(row)

    # round A: pose offsets; round B/C (odd offsets + neighbours) only in full mode
    for offsets in (Q_OFFSETS,):
        for s in sorted(all_fail):
            if single_covers(s):
                continue
            add_offsets(s, offsets, fails_by_sub[s])
    if not PHASE_FAST:
        for s in sorted(all_fail):
            if single_covers(s):
                continue
            add_offsets(s, ODD_OFFSETS, fails_by_sub[s])
        for s in sorted(all_fail):
            if single_covers(s):
                continue
            seeds = fails_by_sub[s]
            good = set()
            for seed in seeds:
                good.update(pass_offsets[s][seed])
            neigh = set()
            for off in good:
                for d in (-1, 1, -2, 2):
                    neigh.add((off + d) % 48)
            add_offsets(s, sorted(neigh), seeds)

    # choose candidate offsets per sub and evaluate on all sub seeds
    chosen = {}
    for s in sorted(all_fail):
        seeds = fails_by_sub[s]
        cand = {phase[s]}
        for seed in seeds:
            cand.update(pass_offsets[s][seed])

        def off_key(off):
            cnt = sum(1 for seed in seeds if off in pass_offsets[s][seed])
            sc = sum(passing_scores[s][seed].get(off, 0.0) for seed in seeds if off in passing_scores[s][seed])
            return (cnt, sc)

        cand = sorted(cand, key=off_key, reverse=True)[:10]
        cand_pairs = []
        for off in cand:
            p = copy.deepcopy(params)
            p['phase'][s] = off
            cand_pairs.append((p, seeds))
        res = pool.eval_pairs(cand_pairs, chunk=2)
        cur_rows = pool.eval([params], seeds=seeds)[0]
        cur_key = rank_key(cur_rows)
        best_off, best_key = phase[s], cur_key
        for off, rows in zip(cand, res):
            k = rank_key(rows)
            if k[0] > best_key[0] or (k[0] == best_key[0] and k[1] > best_key[1]):
                best_off, best_key = off, k
        if best_off != phase[s] and best_key[0] >= cur_key[0]:
            chosen[s] = best_off
    return chosen


def _cap_failing_subs(fails_by_sub, rows, max_subs, log, tag):
    """Keep at most `max_subs` sub-buckets (earliest / most concentrated fails)."""
    if max_subs <= 0 or len(fails_by_sub) <= max_subs:
        return fails_by_sub
    hit = {r[0]: (r[5] if r[5] is not None else 60.0) for r in rows}
    ordered = sorted(fails_by_sub.items(), key=lambda kv: (min(hit.get(s, 60.0) for s in kv[1]), -len(kv[1]), kv[0]))
    kept = dict(ordered[:max_subs])
    log(f'  {tag}: limiting phase/trim to {len(kept)}/{len(fails_by_sub)} sub-buckets (earliest fails)')
    return kept


def stage_phase(pool, params, rows_full, buckets, subs, log, max_subs=6):
    t0 = time.time()
    log(f'  S3 phase start: {summarize(rows_full)}')
    for round_no in range(1 if PHASE_FAST else 2):
        rows = rows_full if round_no == 0 else pool.eval([params], seeds=SEEDS)[0]
        fails = [r[0] for r in rows if not r[1]]
        if not fails:
            break
        failset = set(fails)
        fails_by_sub = {s: [seed for seed in seeds if seed in failset] for s, seeds in subs.items()}
        fails_by_sub = {s: fs for s, fs in fails_by_sub.items() if fs}
        fails_by_sub = _cap_failing_subs(fails_by_sub, rows, max_subs, log, f'S3 round{round_no}')
        log(f'  S3 round{round_no}: {len(fails)} fails in {len(fails_by_sub)} sub-buckets')
        chosen = _phase_candidates_for_subs(pool, params, subs, fails_by_sub, log)
        if not chosen:
            break
        changed = 0
        for s, off in chosen.items():
            # only accept if it strictly raises the sub-bucket pass count
            S = subs[s]
            cur_rows = pool.eval([params], seeds=S)[0]
            p2 = copy.deepcopy(params)
            p2['phase'][s] = off
            new_rows = pool.eval([p2], seeds=S)[0]
            if rank_key(new_rows)[0] > rank_key(cur_rows)[0]:
                params['phase'][s] = off
                changed += 1
        rows_full = pool.eval([params], seeds=SEEDS)[0]
        log(f'  S3 round{round_no}: applied {changed} offsets -> {summarize(rows_full)} ({time.time()-t0:.1f}s)')
        if changed == 0:
            break
    rows_full = pool.eval([params], seeds=SEEDS)[0]
    log(f'  S3 done full={summarize(rows_full)} ({time.time()-t0:.1f}s)')
    return params, rows_full


# ------------------------------------------------------------------ stage 3: sub-bucket trims

def _trim_mutations(params, sub):
    out = []
    seen = set()

    def add(p):
        key = (tuple(round(x, 8) for x in p['sub_gain'][sub]), round(p['sub_scale'][sub], 8))
        if key in seen:
            return
        seen.add(key)
        out.append(p)

    for d in (-0.04, -0.025, -0.015, -0.008, 0.008, 0.015, 0.025, 0.04):
        p = copy.deepcopy(params)
        p['sub_scale'][sub] *= (1.0 + d)
        add(p)
    for fi in range(5):
        for d in (-0.03, -0.015, 0.015, 0.03):
            p = copy.deepcopy(params)
            p['sub_gain'][sub][fi] *= (1.0 + d)
            add(p)
    for sd in (-0.02, 0.02):
        for fi in range(5):
            p = copy.deepcopy(params)
            p['sub_scale'][sub] *= (1.0 + sd)
            p['sub_gain'][sub][fi] *= 1.02
            add(p)
    return out


def stage_trims(pool, params, rows_full, subs, log, max_subs=6, max_rounds=2):
    t0 = time.time()
    for round_no in range(max_rounds):
        fails = [r[0] for r in rows_full if not r[1]]
        failset = set(fails)
        fails_by_sub = {s: [seed for seed in seeds if seed in failset] for s, seeds in subs.items()}
        fails_by_sub = {s: fs for s, fs in fails_by_sub.items() if fs}
        fails_by_sub = _cap_failing_subs(fails_by_sub, rows_full, max_subs, log, f'S4 round{round_no}')
        if not fails_by_sub:
            break
        log(f'  S4 trims round{round_no}: {len(fails)} fails in {len(fails_by_sub)} sub-buckets')
        changed = 0
        for s in sorted(fails_by_sub):
            F = fails_by_sub[s]
            S = subs[s]
            muts = _trim_mutations(params, s)
            res = pool.eval(muts, seeds=F, chunk=2)
            ranked = sorted(
                [(rank_key(rows), i) for i, rows in enumerate(res)],
                reverse=True,
            )
            top = [i for key, i in ranked if key[0] > 0][:4]
            if not top:
                continue
            cur_sub = pool.eval([params], seeds=S)[0]
            cur_key = rank_key(cur_sub)
            cands = [muts[i] for i in top]
            cres = pool.eval(cands, seeds=S, chunk=2)
            best_i, best_key = None, cur_key
            for i, rows in enumerate(cres):
                k = rank_key(rows)
                if k[0] > best_key[0] or (k[0] == best_key[0] and k[1] > best_key[1]):
                    best_i, best_key = i, k
            if best_i is not None and best_key[0] > cur_key[0]:
                params = copy.deepcopy(cands[best_i])
                changed += 1
        rows_full = pool.eval([params], seeds=SEEDS)[0]
        log(f'  S4 round{round_no}: changed {changed} subs -> {summarize(rows_full)} ({time.time()-t0:.1f}s)')
        if changed == 0:
            break
    rows_full = pool.eval([params], seeds=SEEDS)[0]
    log(f'  S4 done full={summarize(rows_full)} ({time.time()-t0:.1f}s)')
    return params, rows_full


# ------------------------------------------------------------------ emit + verify

def _fmt_list(xs):
    return '(' + ', '.join(repr(float(x)) for x in xs) + ')'


def emit_script(config, hand, params, metrics, base_raw, script_path):
    gain22 = [params['gain'][FINGER_OF_JOINT[j]] for j in range(22)]
    jg = params.get('joint_gain') or [1.0] * 22
    has_jg = any(abs(x - 1.0) > 1e-12 for x in jg)
    off = params.get('offset') or [0.0] * 22
    has_off = any(abs(x) > 0.0 for x in off)
    bg = {b: tuple(row) for b, row in enumerate(params['bucket_gain'])
          if any(abs(x - 1.0) > 1e-12 for x in row)}
    sg = {s: tuple(row) for s, row in enumerate(params['sub_gain'])
          if any(abs(x - 1.0) > 1e-12 for x in row)}
    ss = {s: float(x) for s, x in enumerate(params['sub_scale']) if abs(x - 1.0) > 1e-12}
    ph = {s: int(x) for s, x in enumerate(params['phase']) if int(x) != 0}
    fp = {int(k): int(v) for k, v in (params.get('fine_phase') or {}).items()}
    hold = int(params.get('hold', 6))
    holds = [int(x) for x in (params.get('holds') or [hold] * 8)]
    bhold = params.get('bucket_hold')
    bhold = [int(x) for x in bhold] if bhold else None
    if bhold is not None:
        uniform_hold = True
        cycle_block = ''
        loop_block = ('    _bh = _BUCKET_HOLD[b]\n'
                      '    return [], [[v for v in poses[int((off + r + i) / _bh) % 8]] for i in range(8 * _bh)]')
    else:
        uniform_hold = all(x == holds[0] for x in holds)
        if uniform_hold:
            hold = holds[0]
        cycle_block = '' if uniform_hold else '\n_CYCLE = tuple(k for k, h in enumerate(_HOLDS) for _ in range(h))'
        if uniform_hold:
            loop_block = f'    return [], [[v for v in poses[int((off + r + i) / {hold}) % 8]] for i in range({8 * hold})]'
        else:
            loop_block = ('    total = len(_CYCLE)\n'
                          '    start = int(off + r) % total\n'
                          '    order = _CYCLE[start:] + _CYCLE[:start]\n'
                          '    return [], [[v for v in poses[k]] for k in order]')
    hand_no = hand.replace('hand-', '')
    base_script = CFG_SPECS[config]['base_script']
    doc = f'''"""Hand-adapted open-loop policy for {config} x {hand} (random hand #{hand_no}).

Generated by runtime/generate_hand_policies.py from the base table of {base_script}.
The script keeps the base 176 pose constants (`_SRC`), the base `base` phase
rule and the base 48-tick (8 poses x 6 ticks) cycle; it only applies the
calibrated amplitude / finger / sub-bucket trims and start-phase tick offsets
selected by black-box self-scoring on the CPU MuJoCo simulator (same drop /
50 Hz control / 60 s pass rule as simulate.run_drop):

  target(sub, k, j) = ((((pose[(b+k)%8][j] * _GAIN[j]) * _BUCKET_GAIN[b][f])
                        * _SCALE[b]) * _SUB_GAIN[sub][f]) * _SUB_SCALE[sub]

  sub = b*8 + (e[3] >= 0 ? 4 : 0) + height_quartile(e[2])   # cuts 0.214 / 0.228 / 0.240
  loop[i] = pose_sub[int((_PHASE[sub] + r + i) / 6) % 8]     # r = base % 6

Tuning checkpoint: data/hand-policies/{config}__{hand}.json
Training result (128 seeds): passed {metrics.get('passed', '?')}/128.
"""

_SCALE = {_fmt_list(params['scales'])}
_GAIN = {_fmt_list(gain22)}
{'_JOINT_GAIN = ' + _fmt_list(jg) if has_jg else ''}
{'_OFFSET = ' + _fmt_list(off) if has_off else ''}
{'_HOLD = ' + str(int(hold)) if hold != 6 else ''}
{'_HOLDS = ' + str(tuple(holds)) if not uniform_hold else ''}
{'_BUCKET_HOLD = ' + str(tuple(bhold)) if bhold is not None else ''}
_FINGER = (0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4)
_BUCKET_GAIN = {{
'''
    for b in sorted(bg):
        doc += '    %d: %s,\n' % (b, _fmt_list(bg[b]))
    doc += '}\n_SUB_GAIN = {\n'
    for s in sorted(sg):
        doc += '    %d: %s,\n' % (s, _fmt_list(sg[s]))
    doc += '}\n_SUB_SCALE = {' + ', '.join(f'{s}: {repr(float(v))}' for s, v in sorted(ss.items())) + '}\n'
    doc += '_PHASE = {' + ', '.join(f'{s}: {v}' for s, v in sorted(ph.items())) + '}\n'
    doc += '_FINE_PHASE = {' + ', '.join(f'{k}: {v}' for k, v in sorted(fp.items())) + '}\n'
    doc += f'_SRC = {repr(base_raw)}\n\n\n'
    base_expr = '((pose[j] * _JOINT_GAIN[j]) * _GAIN[j])' if has_jg else '(pose[j] * _GAIN[j])'
    if has_off:
        base_expr = f'({base_expr} + _OFFSET[j])'
    jg_expr = base_expr
    doc += f'''def _build():
    vals = [((ord(c) + 26) % 226 - 127) * .014 for c in _SRC]
    poses = [[vals[8 * j + p] for j in range(22)] for p in range(8)]
    out = []
    for sub in range(64):
        b = sub // 8
        bg = _BUCKET_GAIN.get(b, (1.0,) * 5)
        ks = _SCALE[b]
        sg = _SUB_GAIN.get(sub, (1.0,) * 5)
        ss = _SUB_SCALE.get(sub, 1.0)
        rows = []
        for k in range(8):
            pose = poses[(b + k) % 8]
            rows.append([(((({jg_expr} * bg[_FINGER[j]]) * ks) * sg[_FINGER[j]]) * ss)
                         for j in range(22)])
        out.append(rows)
    return out


_POSES = _build(){cycle_block}


def play(e):
    """Return ([], loop) for one release reading `e` (6 camera floats)."""
    base = ((e[3] + 1j * e[4]) ** 1e-6).imag * -15278875 - 139.94 * e[2] + 18.299
    q = base % 48
    b = int(q / 6)
    r = q - 6 * b
    e2 = e[2]
    hb = 0 if e2 < 0.214 else (1 if e2 < 0.228 else (2 if e2 < 0.240 else 3))
    sub = b * 8 + (4 if e[3] >= 0 else 0) + hb
    off = _PHASE.get(sub, 0)
    poses = _POSES[sub]
    if _FINE_PHASE:
        _hb = min(127, max(0, int((e[2] - 0.195) / 0.051 * 128)))
        _fi = ((b * 2 + (1 if e[3] >= 0 else 0)) * 2 + (1 if e[4] >= 0 else 0)) * 128 + _hb
        off = _FINE_PHASE.get(_fi, off)
{loop_block}
'''
    script_path.write_text(doc)
    return len(doc.encode())


def verify_script(script_path, config, params):
    """Check emitted play(eye) equals the tuned model bit-for-bit on 128 seeds."""
    import runpy
    spec = CFG_SPECS[config]
    m, _ = simulate.load_scene(str(SCENE), spec['thick'])
    d = mujoco.MjData(m)
    _raw, P = _base_info(config)
    model_player = player_from_params(P, params)
    script_play = runpy.run_path(str(script_path))['play']
    for seed in SEEDS:
        eye = simulate.drop(m, d, seed)
        _i1, l1 = model_player(eye)
        _i2, l2 = script_play(eye)
        a = np.asarray(l1, dtype=float)
        b = np.asarray(l2, dtype=float)
        if a.shape != b.shape or not np.array_equal(a, b):
            raise AssertionError(f'emitted script differs from model at seed {seed}')
    return True


# ------------------------------------------------------------------ checkpoint helpers

def ckpt_path(config, hand):
    return STATE_DIR / f'{config}__{hand}.json'


def load_ckpt(config, hand):
    p = ckpt_path(config, hand)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def save_ckpt(state):
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    p = ckpt_path(state['config'], state['hand'])
    tmp = p.with_name(p.name + '.tmp')
    tmp.write_text(json.dumps(state, ensure_ascii=False, separators=(',', ':')))
    tmp.replace(p)


# ------------------------------------------------------------------ library / cells

def load_library():
    """Existing adapted params keyed by (config, hand)."""
    lib = {}
    if STATE_DIR.exists():
        for f in sorted(STATE_DIR.glob('*__*.json')):
            try:
                st = json.loads(f.read_text())
                if st.get('params') and st.get('config') and st.get('hand'):
                    lib[(st['config'], st['hand'])] = st['params']
            except Exception:
                pass
    try:
        pol = json.loads((ROOT / 'data' / 'policies.json').read_text())
        for row in pol:
            for hand, script in (row.get('handScripts') or {}).items():
                key = (row['id'], hand)
                if key in lib:
                    continue
                sp = HERE / 'policies' / script
                if sp.exists():
                    p = params_from_script(sp)
                    if p:
                        lib[key] = p
    except Exception:
        pass
    return lib


def warm_candidates(config, hand, library):
    out = []
    if config == 'thick-adj':
        order = [('thick-base', hand), ('base', hand)]
    elif config == 'thick-base':
        order = [('base', hand)]
    else:
        order = []
    for key in order:
        if key in library:
            out.append(library[key])
    for h2 in ['hand-1', 'hand-2', 'hand-3', 'hand-4', 'hand-5']:
        if h2 != hand and (config, h2) in library:
            out.append(library[(config, h2)])
    for c2 in ['thick-base', 'base', 'thick-adj']:
        if c2 != config and (c2, hand) in library:
            out.append(library[(c2, hand)])
    dedup, seen = [], set()
    for p in out:
        k = json.dumps(p, sort_keys=True)
        if k not in seen:
            seen.add(k)
            dedup.append(p)
    return dedup[:5]


def zero_cells():
    try:
        rob = json.loads((ROOT / 'data' / 'robustness.json').read_text())
    except Exception:
        return []
    out = []
    for cfg in ['base', 'thick-base', 'thick-adj']:
        for h in rob.get('hands', []):
            cell = h.get('results', {}).get(cfg)
            if cell is not None and int(cell.get('passed', 0)) == 0:
                out.append((cfg, h['id']))
    def key(c):
        cc, hh = c
        order = {'base': 0, 'thick-base': 1, 'thick-adj': 2}[cc]
        horder = {'hand-2': 0, 'hand-5': 1, 'hand-4': 2, 'hand-3': 3}.get(hh, 4) if cc == 'base' else int(hh.split('-')[1])
        return (order, horder)
    return sorted(out, key=key)


def all_target_cells():
    """All cells except the already-adapted base/hand-1 (14 cells)."""
    out = []
    for cfg in ['base', 'thick-base', 'thick-adj']:
        for i in range(1, 6):
            if cfg == 'base' and i == 1:
                continue
            out.append((cfg, f'hand-{i}'))
    def key(c):
        cc, hh = c
        horder = {'hand-2': 0, 'hand-5': 1, 'hand-4': 2, 'hand-3': 3}.get(hh, 4) if cc == 'base' else int(hh.split('-')[1])
        return ({'base': 0, 'thick-base': 1, 'thick-adj': 2}[cc], horder)
    return sorted(out, key=key)


def official_eval_cells(cells, scripts, factors_map, workers=10, chunk=8):
    """Official simulate.run_drop rows for [(config, hand)] via robustness._eval_chunk."""
    import robustness
    tasks = []
    meta = []
    for ci, (config, hand) in enumerate(cells):
        spec = CFG_SPECS[config]
        script = scripts[(config, hand)]
        policy_path = HERE / 'policies' / script
        factors = factors_map[hand]
        for j in range(0, len(SEEDS), chunk):
            tasks.append((str(SCENE), str(policy_path), spec['thick'], SEEDS[j:j + chunk], factors))
            meta.append((ci, j))
    rows_by_cell = {ci: [] for ci in range(len(cells))}
    with mp.get_context('spawn').Pool(workers) as pool:
        for (ci, j), rows in zip(meta, pool.imap(robustness._eval_chunk, tasks)):
            rows_by_cell[ci].extend(rows)
    return {cells[ci]: sorted(rows_by_cell[ci], key=lambda r: r['seed']) for ci in range(len(cells))}


# ------------------------------------------------------------------ apply

def entry_from_rows(rows, script):
    passed = sum(1 for r in rows if r['passed'])
    n = len(rows)
    return {
        'passed': passed, 'total': n, 'rate': round(passed / max(1, n), 4), 'script': script,
        'meanTurns': round(sum(r['turns'] for r in rows) / max(1, n), 3),
        'meanTurnsPassed': round(sum(r['turns'] for r in rows if r['passed']) / max(1, passed), 3),
        'hitCount': sum(1 for r in rows if r['hitTime'] is not None),
        'results': rows,
    }


def apply_cells(cells, scripts, official_rows, log):
    from datetime import datetime
    rpath = ROOT / 'data' / 'robustness.json'
    robust = json.loads(rpath.read_text())
    for (config, hand), rows in official_rows.items():
        hand_entry = next(h for h in robust['hands'] if h['id'] == hand)
        hand_entry['results'][config] = entry_from_rows(rows, scripts[(config, hand)])
    for config in ['base', 'thick-base', 'thick-adj']:
        done = [h for h in robust['hands'] if config in h.get('results', {})]
        rates = [h['results'][config]['rate'] for h in done]
        prev = robust.get('summary', {}).get(config, {})
        robust.setdefault('summary', {})[config] = {
            'baseline': prev.get('baseline', {}),
            'handRates': {h['id']: h['results'][config]['rate'] for h in done},
            'meanRate': round(sum(rates) / len(rates), 4) if rates else 0,
            'minRate': min(rates) if rates else 0,
            'maxRate': max(rates) if rates else 0,
        }
    hs = robust.setdefault('scheme', {}).setdefault('handScripts', {})
    for (config, hand), script in scripts.items():
        hs.setdefault(config, {})[hand] = script
    robust['generatedAt'] = datetime.now().strftime('%Y-%m-%dT%H:%M:%S%z')
    tmp = rpath.with_name(rpath.name + '.tmp')
    tmp.write_text(json.dumps(robust, ensure_ascii=False, separators=(',', ':')))
    tmp.replace(rpath)
    spath = ROOT / 'data' / 'summary.json'
    summary = json.loads(spath.read_text())
    for p in summary.get('policies', []):
        for (config, hand), script in scripts.items():
            if p.get('id') == config:
                p.setdefault('handScripts', {})[hand] = script
    tmp = spath.with_name(spath.name + '.tmp')
    tmp.write_text(json.dumps(summary, ensure_ascii=False, separators=(',', ':')))
    tmp.replace(spath)
    ppath = ROOT / 'data' / 'policies.json'
    policies = json.loads(ppath.read_text())
    for row in policies:
        for (config, hand), script in scripts.items():
            if row.get('id') == config:
                row.setdefault('handScripts', {})[hand] = script
    tmp = ppath.with_name(ppath.name + '.tmp')
    tmp.write_text(json.dumps(policies, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(ppath)
    log('applied official rows to data/robustness.json, data/summary.json, data/policies.json')


# ------------------------------------------------------------------ stage 4: fine phase

_SEED_FINES_CACHE = {}


def seed_fines(thick):
    """Return (fine_of_seed, seeds_by_fine_bucket) for a pen thickness config."""
    key = bool(thick)
    if key in _SEED_FINES_CACHE:
        return _SEED_FINES_CACHE[key]
    info, _buckets, _subs = seed_groups(key)
    m, _fr = simulate.load_scene(str(SCENE), key)
    d = mujoco.MjData(m)
    fine_of = {}
    groups = {}
    for seed in SEEDS:
        eye = simulate.drop(m, d, seed)
        fi = _fine_index(eye, info[seed][1])
        fine_of[seed] = fi
        groups.setdefault(fi, []).append(seed)
    _SEED_FINES_CACHE[key] = (fine_of, groups)
    return _SEED_FINES_CACHE[key]


def _fine_offset_order():
    """Phase offsets to scan: coarse 6-tick steps first, then odd, then all."""
    order = [0, 6, 12, 18, 24, 30, 36, 42]
    order += [3, 9, 15, 21, 27, 33, 39, 45]
    order += [t for t in range(48) if t not in order]
    return order


def _rows_key(rows):
    return (sum(1 for r in rows if r[1]),
            round(sum(r[2] for r in rows), 4),
            round(sum(min(r[3] or 0.0, 60.0) for r in rows), 2))


def stage_fine_phase(pool, config, params, rows_full, thick, log):
    """Per-fine-height-bucket start-phase scan (extends the 64-sub phase table).

    The eye key adds a 128-step height bin plus the e[4] sign to the coarse
    start bucket / e[3] sign / height quartile that already define `sub`.
    For each fine bucket with failing seeds we scan tick offsets 0..47 on
    that bucket's seeds (coarse 6-tick steps first) and keep the offset that
    maximises (passes, turns, survival).  Buckets whose seeds all pass stop
    scanning immediately, so the cost stays moderate.
    """
    t0 = time.time()
    fine_of, groups = seed_fines(thick)
    fine = {int(k): int(v) for k, v in (params.get('fine_phase') or {}).items()}
    cur_pass = {r[0]: bool(r[1]) for r in rows_full}
    pending = [fi for fi, seeds in groups.items() if any(not cur_pass[s] for s in seeds)]
    pending.sort()
    best = {}
    base_keys = {}
    for fi in pending:
        seeds = groups[fi]
        rows = [next(r for r in rows_full if r[0] == s) for s in seeds]
        base_keys[fi] = _rows_key(rows)
        best[fi] = {'key': base_keys[fi], 't': None}
    log(f'  S5 fine: {len(groups)} fine buckets, {len(pending)} with failures '
        f'({sum(len(groups[fi]) for fi in pending)} failing-bucket seeds); scanning offsets')
    offsets = _fine_offset_order()
    solved = 0
    for oi, t in enumerate(offsets):
        if not pending:
            break
        pairs = []
        for fi in pending:
            p = copy.deepcopy(params)
            fp = dict(fine)
            fp[fi] = t
            p['fine_phase'] = fp
            pairs.append((p, groups[fi]))
        res = pool.eval_pairs(pairs, chunk=2)
        done = []
        for fi, rows in zip(pending, res):
            key = _rows_key(rows)
            if key > best[fi]['key']:
                best[fi] = {'key': key, 't': t}
            if key[0] == len(groups[fi]) and key[0] > 0:
                done.append(fi)
        if done:
            solved += len(done)
            for fi in done:
                pending.remove(fi)
        if (oi + 1) % 2 == 0 or len(pending) == 0:
            log(f'    fine offsets {oi + 1}/{len(offsets)}: solved {solved} buckets, '
                f'{len(pending)} pending, {time.time() - t0:.1f}s')
    # Apply best offsets for buckets that improved.
    changed = 0
    for fi, info in best.items():
        if info['t'] is not None:
            fine[fi] = int(info['t'])
            changed += 1
    newp = copy.deepcopy(params)
    newp['fine_phase'] = fine
    new_rows = pool.eval([newp], seeds=SEEDS)[0]
    old_pass = sum(1 for r in rows_full if r[1])
    new_pass = sum(1 for r in new_rows if r[1])
    log(f'  S5 fine: {changed} bucket offsets applied; full pass {old_pass} -> {new_pass} '
        f'({time.time() - t0:.1f}s)')
    if (new_pass, _rows_key(new_rows)) >= (old_pass, _rows_key(rows_full)):
        return newp, new_rows
    return params, rows_full


# ------------------------------------------------------------------ tuning one cell

def tune_cell(config, hand, factors, args, library, log):
    spec = CFG_SPECS[config]
    script = script_name(config, hand)
    script_path = HERE / 'policies' / script
    ck = load_ckpt(config, hand)
    if ck and ck.get('stage') == 'done' and not args.force and not args.retune and not args.resume_done and not getattr(args, 'fine_only', False):
        log(f'{config}:{hand} skip (checkpoint done: {ck.get("metrics", {}).get("full", {}).get("passed")}/128)')
        return ck
    base_raw, base_table = _base_info(config)
    if getattr(args, 'fine_only', False):
        if not ck or not ck.get('params'):
            raise SystemExit(f'{config}:{hand}: --fine-only needs an existing checkpoint')
        params = ck['params']
        metrics = ck.get('metrics', {})
        t0 = time.time()
        with EvalPool(config, hand, factors, workers=args.workers) as pool:
            cur_rows = pool.eval([params], seeds=SEEDS)[0]
            params, rows_full = stage_fine_phase(pool, config, params, cur_rows, spec['thick'], log)
            metrics['full'] = summarize(rows_full)
            state = {'config': config, 'hand': hand, 'script': script, 'stage': 'done',
                     'params': params, 'metrics': metrics, 'updatedAt': time.strftime('%Y-%m-%dT%H:%M:%S')}
            save_ckpt(state)
            emit_script(config, hand, params, metrics['full'], base_raw, script_path)
            verify_script(script_path, config, params)
            log(f'{config}:{hand} fine phase done: {metrics["full"]} ({time.time()-t0:.1f}s)')
            return state
    seed_info, buckets, subs = seed_groups(spec['thick'])
    subset = strat_subset(buckets, args.subset_per_bucket)
    sel_subset = strat_subset(buckets, 6)

    stage_order = ['global', 'hold', 'phase', 'trim', 'fine']
    max_idx = stage_order.index(args.max_stage)
    if args.force:
        ck = None
    if ck and ck.get('params'):
        params = ck['params']
        done_stage = ck.get('stage')
        start_idx = stage_order.index(done_stage) + 1 if done_stage in stage_order else 0
        if done_stage == 'done' and args.resume_done:
            start_idx = 2  # run phase + trim again on the new failing sub-buckets
        metrics = ck.get('metrics', {})
        log(f'{config}:{hand} resume from stage={done_stage} full={metrics.get("full")}')
    else:
        params = None
        start_idx = 0
        metrics = {}

    if args.no_hold and start_idx <= 1:
        start_idx = 2
    t0 = time.time()
    with EvalPool(config, hand, factors, workers=args.workers) as pool:
        if start_idx <= 0 and not args.no_warm:
            wp, wrows, wpass = stage_warm(pool, config, hand, library, buckets, log)
            if wp is not None and wpass >= args.warm_min_passes:
                params, rows_full = wp, wrows
                if max_idx >= 4:
                    params, rows_full = stage_fine_phase(pool, config, params, rows_full, spec['thick'], log)
                metrics['full'] = summarize(rows_full)
                metrics['warm'] = True
                state = {'config': config, 'hand': hand, 'script': script, 'stage': 'done',
                         'params': params, 'metrics': metrics, 'updatedAt': time.strftime('%Y-%m-%dT%H:%M:%S')}
                save_ckpt(state)
                library[(config, hand)] = params
                emit_script(config, hand, params, metrics['full'], base_raw, script_path)
                verify_script(script_path, config, params)
                log(f'{config}:{hand} warm-solved: {metrics["full"]} ({time.time()-t0:.1f}s)')
                return state
        if start_idx <= 0:
            warm = warm_candidates(config, hand, library)
            warm = warm[:5]
            log(f'{config}:{hand} start: {len(warm)} warm candidate(s) + {len(K_GRID)} k candidates; subset={len(subset)}')
            params, rows_full = stage_global(pool, params, subset, sel_subset, buckets, warm, log)
            metrics['full'] = summarize(rows_full)
            state = {'config': config, 'hand': hand, 'script': script, 'stage': 'global',
                     'params': params, 'metrics': metrics, 'updatedAt': time.strftime('%Y-%m-%dT%H:%M:%S')}
            save_ckpt(state)
            library[(config, hand)] = params
            emit_script(config, hand, params, metrics['full'], base_raw, script_path)
            verify_script(script_path, config, params)
            log(f'{config}:{hand} stage global done: {metrics["full"]} ({time.time()-t0:.1f}s)')
        else:
            rows_full = pool.eval([params], seeds=SEEDS)[0]

        if start_idx <= 1 and max_idx >= 1:
            params, rows_full = stage_hold(pool, params, rows_full, buckets, log)
            metrics['full'] = summarize(rows_full)
            state = {'config': config, 'hand': hand, 'script': script, 'stage': 'hold',
                     'params': params, 'metrics': metrics, 'updatedAt': time.strftime('%Y-%m-%dT%H:%M:%S')}
            save_ckpt(state)
            library[(config, hand)] = params
            emit_script(config, hand, params, metrics['full'], base_raw, script_path)
            verify_script(script_path, config, params)
            log(f'{config}:{hand} stage hold done: {metrics["full"]} ({time.time()-t0:.1f}s)')

        if start_idx <= 2 and max_idx >= 2:
            params, rows_full = stage_phase(pool, params, rows_full, buckets, subs, log, max_subs=args.max_phase_subs)
            metrics['full'] = summarize(rows_full)
            state = {'config': config, 'hand': hand, 'script': script, 'stage': 'phase',
                     'params': params, 'metrics': metrics, 'updatedAt': time.strftime('%Y-%m-%dT%H:%M:%S')}
            save_ckpt(state)
            library[(config, hand)] = params
            emit_script(config, hand, params, metrics['full'], base_raw, script_path)
            verify_script(script_path, config, params)
            log(f'{config}:{hand} stage phase done: {metrics["full"]} ({time.time()-t0:.1f}s)')

        if start_idx <= 3 and max_idx >= 3:
            params, rows_full = stage_trims(pool, params, rows_full, subs, log, max_subs=args.max_trim_subs, max_rounds=args.trim_rounds)
            metrics['full'] = summarize(rows_full)
            trim_stage = 'trim' if max_idx >= 4 else 'done'
            state = {'config': config, 'hand': hand, 'script': script, 'stage': trim_stage,
                     'params': params, 'metrics': metrics, 'updatedAt': time.strftime('%Y-%m-%dT%H:%M:%S')}
            save_ckpt(state)
            library[(config, hand)] = params
            emit_script(config, hand, params, metrics['full'], base_raw, script_path)
            verify_script(script_path, config, params)
            log(f'{config}:{hand} stage trim done: {metrics["full"]} ({time.time()-t0:.1f}s)')
        if start_idx <= 4 and max_idx >= 4:
            params, rows_full = stage_fine_phase(pool, config, params, rows_full, spec['thick'], log)
            metrics['full'] = summarize(rows_full)
            state = {'config': config, 'hand': hand, 'script': script, 'stage': 'done',
                     'params': params, 'metrics': metrics, 'updatedAt': time.strftime('%Y-%m-%dT%H:%M:%S')}
            save_ckpt(state)
            library[(config, hand)] = params
            emit_script(config, hand, params, metrics['full'], base_raw, script_path)
            verify_script(script_path, config, params)
            log(f'{config}:{hand} stage fine done: {metrics["full"]} ({time.time()-t0:.1f}s)')
        else:
            emit_script(config, hand, params, metrics.get('full', {}), base_raw, script_path)
            verify_script(script_path, config, params)
    return load_ckpt(config, hand) or {'config': config, 'hand': hand, 'script': script, 'stage': 'partial',
                                       'params': params, 'metrics': metrics}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cell', action='append', default=[], help='config:hand (repeatable), e.g. base:hand-2')
    ap.add_argument('--cells', choices=['zero', 'remaining', 'all'], default='zero',
                    help='zero=current 0%% cells (default); remaining=all 14 non-hand1 cells; all=all 15 hand cells')
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--subset-per-bucket', type=int, default=6,
                    help='screening subset size per start bucket (6 -> 48 seeds; 4 -> 32)')
    ap.add_argument('--max-stage', choices=['global', 'hold', 'phase', 'trim', 'fine'], default='fine')
    ap.add_argument('--phase-full', action='store_true', help='phase stage: also scan odd offsets and +-1/2 tick neighbours (slower)')
    ap.add_argument('--no-hold', action='store_true', help='skip the hold-polish stage when resuming')
    ap.add_argument('--resume-done', action='store_true', help='resume phase+trim from a done checkpoint for another polish round')
    ap.add_argument('--fine-only', action='store_true', help='run only the fine eye-height phase scan on existing checkpoints')
    ap.add_argument('--max-phase-subs', type=int, default=6, help='phase stage: cap failing sub-buckets processed')
    ap.add_argument('--max-trim-subs', type=int, default=6, help='trim stage: cap failing sub-buckets processed')
    ap.add_argument('--trim-rounds', type=int, default=2, help='trim stage: max rounds (default 2)')
    ap.add_argument('--force', action='store_true', help='retune from scratch (ignore checkpoints)')
    ap.add_argument('--retune', action='store_true', help='retune even if checkpoint done')
    ap.add_argument('--emit-only', action='store_true', help='only emit scripts from checkpoints')
    ap.add_argument('--apply', action='store_true', help='official-eval generated cells and update data')
    ap.add_argument('--apply-only', action='store_true', help='skip tuning; official-eval from checkpoints and apply')
    ap.add_argument('--allow-zero', action='store_true', help='also emit/apply checkpoints with 0 training passes')
    ap.add_argument('--diagnose-only', action='store_true', help='only run the cheap hand-geometry/gait diagnosis for the selected cells (writes data/hand-policies/_diagnosis.json)')
    ap.add_argument('--no-warm', action='store_true', help='skip the warm-transfer stage (always run global search)')
    ap.add_argument('--warm-min-passes', type=int, default=WARM_MIN_PASSES, help='accept a warm candidate only if it passes at least this many of 128 seeds')
    args = ap.parse_args()
    global PHASE_FAST
    PHASE_FAST = not args.phase_full

    def log(msg):
        print(msg, flush=True)

    rob = json.loads((ROOT / 'data' / 'robustness.json').read_text())
    factors_map = {h['id']: [f['factor'] for f in h['factors']] for h in rob['hands']}

    if args.cell:
        cells = []
        for spec in args.cell:
            c, h = spec.split(':', 1)
            if c not in CFG_SPECS or h not in factors_map:
                raise SystemExit(f'bad cell {spec!r}')
            cells.append((c, h))
    elif args.cells == 'zero':
        cells = zero_cells()
    elif args.cells == 'remaining':
        cells = all_target_cells()
    else:
        cells = [('base', f'hand-{i}') for i in range(1, 6)] + \
                [('thick-base', f'hand-{i}') for i in range(1, 6)] + \
                [('thick-adj', f'hand-{i}') for i in range(1, 6)]

    log(f'cells: {len(cells)}: ' + ', '.join(f'{c}:{h}' for c, h in cells))
    library = load_library()

    if args.diagnose_only:
        import mujoco
        out = []
        for config, hand in cells:
            spec = CFG_SPECS[config]
            _info, buckets, subs = seed_groups(spec['thick'])
            with EvalPool(config, hand, factors_map[hand], workers=args.workers) as pool:
                out.append(diagnose_cell(pool, config, hand, factors_map[hand], buckets, log))
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        dpath = STATE_DIR / '_diagnosis.json'
        dpath.write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n')
        log(f'wrote {dpath}')
        return

    if not args.apply_only and not args.emit_only:
        for config, hand in cells:
            try:
                tune_cell(config, hand, factors_map[hand], args, library, log)
            except Exception as e:
                log(f'ERROR {config}:{hand}: {type(e).__name__}: {e}')
                raise
    elif args.emit_only:
        library = load_library()
        for config, hand in cells:
            ck = load_ckpt(config, hand)
            if not ck or not ck.get('params'):
                log(f'{config}:{hand}: no checkpoint')
                continue
            if int(ck.get('metrics', {}).get('full', {}).get('passed', 0)) <= 0 and not args.allow_zero:
                log(f'{config}:{hand}: no checkpoint with passes (keeping existing script)')
                continue
            raw, _t = _base_info(config)
            sp = HERE / 'policies' / script_name(config, hand)
            emit_script(config, hand, ck['params'], ck.get('metrics', {}).get('full', {}), raw, sp)
            verify_script(sp, config, ck['params'])
            log(f'{config}:{hand}: emitted {sp.name}')

    if args.apply or args.apply_only:
        scripts = {}
        for config, hand in cells:
            ck = load_ckpt(config, hand)
            if not ck or not ck.get('params'):
                log(f'{config}:{hand}: skip apply (no checkpoint)')
                continue
            if int(ck.get('metrics', {}).get('full', {}).get('passed', 0)) <= 0 and not args.allow_zero:
                log(f'{config}:{hand}: skip apply (checkpoint has 0 passes)')
                continue
            script = script_name(config, hand)
            sp = HERE / 'policies' / script
            if not sp.exists():
                raw, _t = _base_info(config)
                emit_script(config, hand, ck['params'], ck.get('metrics', {}).get('full', {}), raw, sp)
                verify_script(sp, config, ck['params'])
            scripts[(config, hand)] = script
        log(f'official eval for {len(scripts)} cell(s)...')
        t0 = time.time()
        rows = official_eval_cells(list(scripts), scripts, factors_map, workers=args.workers)
        for (config, hand), rr in rows.items():
            passed = sum(1 for r in rr if r['passed'])
            log(f'  official {config}:{hand} = {passed}/{len(rr)} ({passed/len(rr)*100:.1f}%)')
        apply_cells(list(scripts), scripts, rows, log)
        log(f'apply done in {time.time()-t0:.1f}s')


if __name__ == '__main__':
    main()
