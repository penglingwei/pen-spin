#!/usr/bin/env python3
"""Finger-length robustness experiment for the 365-byte pen-spin script.

Each random "hand" scales the finger link lengths of the Unitree Dex5-S model
(`unitree/scene.npz`, compiled MJB) while keeping the palm, joint axes, joint
limits, collision-mesh shapes and masses unchanged:

* palm -> knuckle offsets (bodies 2, 6, 11, 15, 19): U(0.90, 1.10)  (+-10%)
* inter-joint phalanx offsets (the other 17 finger bodies): U(0.85, 1.15) (+-15%)

Those ranges approximate adult human variation: hand length 5th-95th
percentile is roughly +-8-10% and individual phalanx lengths vary by roughly
+-10-15% across adults.  Every finger link is scaled independently, so hands
with long index / short little finger (etc.) are included.

By default the policy (`365b.py` / `365b-thick.py`) is unchanged: `play(eye)`
only sees the release camera reading, which depends on the fixed palm frame,
so a given seed picks the same start pose for every hand.  This isolates the
effect of hand geometry on the same open-loop joint targets.  A config entry
may override its script for one hand via `handScripts`
(e.g. base + hand-1 -> 365b-hand1.py, the hand-1-adapted script); the
per-hand `script` field records which script produced the rows.

Usage:
  .runtime/venv/bin/python runtime/robustness.py --hands 6 --seed-count 64 \
      --only-configs base,thick-adj --workers 10 --out data/robustness.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import simulate  # noqa: E402

# Finger bodies (body 1 = palm, body 24 = pen): index 2-5, little 6-10,
# middle 11-14, ring 15-18, thumb 19-23.
FINGER_BODIES = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]
BASE_BODIES = {2, 6, 11, 15, 19}
BASE_RANGE = (0.90, 1.10)
PHALANX_RANGE = (0.85, 1.15)

_FINGER_NAMES = {
    2: 'index_finger_roll1', 3: 'index_finger_yaw', 4: 'index_finger_roll2', 5: 'index_finger_roll3',
    6: 'little_finger_pitch', 7: 'little_finger_roll1', 8: 'little_finger_yaw', 9: 'little_finger_roll2', 10: 'little_finger_roll3',
    11: 'middle_finger_roll1', 12: 'middle_finger_yaw', 13: 'middle_finger_roll2', 14: 'middle_finger_roll3',
    15: 'ring_finger_roll1', 16: 'ring_finger_yaw', 17: 'ring_finger_roll2', 18: 'ring_finger_roll3',
    19: 'thumb_pitch', 20: 'thumb_roll', 21: 'thumb_yaw1', 22: 'thumb_yaw2', 23: 'thumb_yaw3',
}

_RAW = {}


def load_raw(scene_path, thick):
    key = (str(scene_path), bool(thick))
    if key not in _RAW:
        with np.load(scene_path) as scene:
            model = scene['mjb_thick' if thick else 'mjb']
            friction = (scene['static'], scene['dynamic'], scene['speed'].item())
        _RAW[key] = (model.tobytes(), friction)
    return _RAW[key]


def make_hand(scene_path, thick, factors):
    """Return (model, friction) with finger link offsets scaled by `factors`."""
    raw, friction = load_raw(scene_path, thick)
    m = mujoco.MjModel.from_binary_path('hand.mjb', {'hand.mjb': raw})
    base = mujoco.MjModel.from_binary_path('hand.mjb', {'hand.mjb': raw})
    for body, factor in zip(FINGER_BODIES, factors):
        m.body_pos[body] = base.body_pos[body] * float(factor)
    return m, friction


def draw_factors(hand_seed, amplitude=None):
    rng = np.random.default_rng(hand_seed)
    if amplitude is not None:
        base_range = (1.0 - amplitude * 2 / 3, 1.0 + amplitude * 2 / 3)
        phalanx_range = (1.0 - amplitude, 1.0 + amplitude)
    else:
        base_range, phalanx_range = BASE_RANGE, PHALANX_RANGE
    factors = []
    for body in FINGER_BODIES:
        lo, hi = base_range if body in BASE_BODIES else phalanx_range
        factors.append(float(rng.uniform(lo, hi)))
    return factors


def describe_factors(factors):
    return [
        {
            'body': body,
            'name': _FINGER_NAMES[body],
            'kind': 'base' if body in BASE_BODIES else 'phalanx',
            'factor': float(factor),  # full precision: replay must reproduce the recorded outcome exactly
        }
        for body, factor in zip(FINGER_BODIES, factors)
    ]


def _row(seed, meta):
    return {
        'seed': int(seed),
        'passed': bool(meta['passed']),
        'turns': round(float(meta['turns']), 4),
        'touched': bool(meta['touched']),
        'touchTime': meta['touchTime'],
        'hitTime': meta['hitTime'],
        'warning': bool(meta['warning']),
        'startPose': meta['startPose'],
    }


def _eval_chunk(task):
    """Evaluate a chunk of seeds with one modified model (built once)."""
    scene_path, policy_path, thick, seeds, factors = task
    m, friction = make_hand(scene_path, thick, factors)
    d = mujoco.MjData(m)
    rows = []
    for seed in seeds:
        meta = simulate.run_drop(m, d, friction, policy_path, seed, record=False, stop_on_hit=True)
        rows.append(_row(seed, meta))
    return rows


def baseline_from_summary(path):
    try:
        summary = json.loads(path.read_text())
        out = {}
        for p in summary.get('policies', []):
            out[p['id']] = {
                'passed': int(p['passed']),
                'total': int(p['total']),
                'rate': round(float(p['passed']) / max(1, int(p['total'])), 4),
            }
        return out
    except Exception:
        return {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', type=Path, default=HERE / 'scene.npz')
    parser.add_argument('--config', type=Path, default=HERE.parent / 'data' / 'policies.json')
    parser.add_argument('--seed-start', type=int, default=845230)
    parser.add_argument('--seed-count', type=int, default=64)
    parser.add_argument("--hands", type=int, default=5)
    parser.add_argument('--hand-seed-base', type=int, default=20261231)
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--chunk', type=int, default=8)
    parser.add_argument('--only-configs', default='')
    parser.add_argument('--amplitude', type=float, default=None, help='override ranges: phalanx +-a, base +-2a/3 (e.g. 0.03)')
    parser.add_argument('--out', type=Path, default=HERE.parent / 'data' / 'robustness.json')
    parser.add_argument('--sanity', action='store_true', help='only run one baseline-seed check and exit')
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    if args.only_configs:
        wanted = set(args.only_configs.split(','))
        config = [c for c in config if c['id'] in wanted]
    seeds = list(range(args.seed_start, args.seed_start + args.seed_count))

    if args.sanity:
        m, friction = make_hand(args.scene, False, [1.0] * len(FINGER_BODIES))
        d = mujoco.MjData(m)
        meta = simulate.run_drop(m, d, friction, HERE / 'policies' / '365b.py', 845230, record=False)
        print('sanity seed 845230: passed', meta['passed'], 'turns', meta['turns'], 'hit', meta['hitTime'])
        return

    hands = []
    for i in range(1, args.hands + 1):
        hand_seed = args.hand_seed_base + i
        hands.append({'id': f'hand-{i}', 'handSeed': hand_seed, 'factors': draw_factors(hand_seed, args.amplitude)})

    base_range = [round(1 - args.amplitude * 2 / 3, 4), round(1 + args.amplitude * 2 / 3, 4)] if args.amplitude is not None else list(BASE_RANGE)
    phalanx_range = [round(1 - args.amplitude, 4), round(1 + args.amplitude, 4)] if args.amplitude is not None else list(PHALANX_RANGE)

    def build_out():
        summary = {}
        for entry in config:
            done_hands = [hand for hand in hands if entry['id'] in hand.get('results', {})]
            if not done_hands:
                continue
            rates = [hand['results'][entry['id']]['rate'] for hand in done_hands]
            summary[entry['id']] = {
                'baseline': baseline_from_summary(HERE.parent / 'data' / 'summary.json').get(entry['id'], {}),
                'handRates': {hand['id']: hand['results'][entry['id']]['rate'] for hand in done_hands},
                'meanRate': round(sum(rates) / len(rates), 4),
                'minRate': min(rates),
                'maxRate': max(rates),
            }
        return {
            'ok': True,
            'generatedAt': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
            'engine': {
                'mujoco': mujoco.__version__,
                'numpy': np.__version__,
                'python': sys.version.split()[0],
                'source': 'runtime/robustness.py (scales finger body offsets on the same scene; same run_drop as unitree/eval.py; stops at first floor contact for failing drops)',
            },
            'scheme': {
                'description': 'Finger link lengths randomised per hand: palm->knuckle offsets and inter-joint phalanx offsets, independent per link; palm, joint axes/limits, mesh shapes and masses unchanged.',
                'baseRange': base_range,
                'phalanxRange': phalanx_range,
                'amplitude': args.amplitude,
                'baseBodies': sorted(BASE_BODIES),
                'phalanxBodies': [b for b in FINGER_BODIES if b not in BASE_BODIES],
                'palmFixed': True,
                'massesUnchanged': True,
                'meshShapesUnchanged': True,
                'seeds': {'start': args.seed_start, 'count': args.seed_count},
                'handCount': len(hands),
                'handSeedBase': args.hand_seed_base,
                'handSeeds': [hand['handSeed'] for hand in hands],
                'rangesRationale': 'Adult hand length 5th-95th percentile is about +-8-10%; individual phalanx lengths vary about +-10-15% across adults.',
                'handScripts': {
                    entry['id']: entry['handScripts']
                    for entry in config
                    if entry.get('handScripts')
                },
            },
            'hands': [
                {
                    'id': hand['id'],
                    'handSeed': hand['handSeed'],
                    'factors': describe_factors(hand['factors']),
                    'results': hand.get('results', {}),
                }
                for hand in hands
            ],
            'summary': summary,
        }

    def save():
        out = build_out()
        text = json.dumps(out, ensure_ascii=False, separators=(',', ':'))
        tmp = args.out.with_name(args.out.name + '.tmp')
        tmp.write_text(text)
        tmp.replace(args.out)
        return out

    from multiprocessing import Pool

    started = time.monotonic()
    pool = Pool(processes=max(1, args.workers))
    try:
        for entry in config:
            t0 = time.monotonic()
            for hand in hands:
                # A hand-specific policy script may override the row's default
                # script (e.g. hand-1 uses 365b-hand1.py for the 16 mm pen).
                script = entry.get('handScripts', {}).get(hand['id'], entry['script'])
                policy_path = HERE / 'policies' / script
                chunks = [seeds[i : i + args.chunk] for i in range(0, len(seeds), args.chunk)]
                tasks = [
                    (str(args.scene), str(policy_path), bool(entry.get('thick')), chunk, hand['factors'])
                    for chunk in chunks
                ]
                rows = []
                for part in pool.imap_unordered(_eval_chunk, tasks):
                    rows.extend(part)
                rows.sort(key=lambda r: r['seed'])
                passed = sum(1 for r in rows if r['passed'])
                hand.setdefault('results', {})[entry['id']] = {
                    'passed': passed,
                    'total': len(rows),
                    'rate': round(passed / max(1, len(rows)), 4),
                    'script': script,
                    'meanTurns': round(sum(r['turns'] for r in rows) / max(1, len(rows)), 3),
                    'meanTurnsPassed': round(sum(r['turns'] for r in rows if r['passed']) / max(1, passed), 3),
                    'hitCount': sum(1 for r in rows if r['hitTime'] is not None),
                    'results': rows,
                }
                print(
                    f'{entry["id"]:10s} {hand["id"]}: {passed}/{len(rows)} ({passed / len(rows):.1%}) [{time.monotonic() - t0:.0f}s]',
                    file=sys.stderr,
                    flush=True,
                )
                save()
            print(f'== {entry["id"]} done in {time.monotonic() - t0:.1f}s', file=sys.stderr, flush=True)
    finally:
        pool.close()
        pool.join()

    out = save()
    print(f'wrote {args.out} in {time.monotonic() - started:.1f}s', file=sys.stderr, flush=True)
    for cid, s in out['summary'].items():
        print(
            f'{cid}: baseline {s["baseline"].get("rate", "?")} -> hands mean {s["meanRate"]:.1%} '
            f'range [{s["minRate"]:.1%}, {s["maxRate"]:.1%}]',
            file=sys.stderr,
            flush=True,
        )


if __name__ == '__main__':
    main()
