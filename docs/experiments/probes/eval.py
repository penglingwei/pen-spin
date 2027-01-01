import json, sys, time, argparse
from pathlib import Path
from multiprocessing import Pool
ROOT = Path('/Users/penglingwei/Documents/heuristic-learning/pen-spin')
sys.path.insert(0, str(ROOT/'runtime'))
import simulate, robustness
import mujoco, numpy as np

ROBUST = json.loads((ROOT/'data/robustness.json').read_text())
FACTORS = {h['id']: [f['factor'] for f in h['factors']] for h in ROBUST['hands']}
FACTORS['nominal'] = [1.0]*22
SEEDS = list(range(845230, 845358))

def _work(task):
    scene, policy, thick, seeds, factors = task
    m, fr = robustness.make_hand(scene, thick, factors)
    d = mujoco.MjData(m)
    rows = []
    for seed in seeds:
        meta = simulate.run_drop(m, d, fr, policy, seed, record=False, stop_on_hit=True)
        rows.append({'seed': seed, **{k: meta[k] for k in ('passed','turns','touched','touchTime','hitTime','startPose','endTime','warning')}})
    return rows

def evaluate(policy_path, seeds=SEEDS, hand='hand-1', thick=False, workers=10, chunk=8):
    factors = FACTORS[hand]
    tasks = [(str(ROOT/'runtime/scene.npz'), str(policy_path), bool(thick), seeds[i:i+chunk], factors) for i in range(0, len(seeds), chunk)]
    rows = []
    if workers > 1 and len(tasks) > 1:
        with Pool(workers) as pool:
            for part in pool.imap_unordered(_work, tasks):
                rows.extend(part)
    else:
        for t in tasks: rows.extend(_work(t))
    rows.sort(key=lambda r: r['seed'])
    return rows

def summarize(rows):
    passed = [r for r in rows if r['passed']]
    return {
        'passed': len(passed), 'total': len(rows), 'rate': round(len(passed)/max(1,len(rows)),4),
        'meanTurns': round(sum(r['turns'] for r in rows)/max(1,len(rows)),3),
        'meanTurnsPassed': round(sum(r['turns'] for r in passed)/max(1,len(passed)),3) if passed else 0,
        'touched': sum(r['touched'] for r in rows),
        'hit': sum(r['hitTime'] is not None for r in rows),
        'medianHitTime': round(float(np.median([r['hitTime'] for r in rows if r['hitTime'] is not None] or [0])),3),
        'warning': sum(bool(r['warning']) for r in rows),
    }

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--policy', required=True)
    ap.add_argument('--hand', default='hand-1')
    ap.add_argument('--thick', action='store_true')
    ap.add_argument('--details', action='store_true')
    ap.add_argument('--seeds', default='')
    ap.add_argument('--workers', type=int, default=10)
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(',')] if a.seeds else SEEDS
    t = time.time()
    rows = evaluate(a.policy, seeds, a.hand, a.thick, a.workers)
    s = summarize(rows)
    print('elapsed %.2fs' % (time.time()-t), json.dumps(s, ensure_ascii=False))
    if a.details:
        bypose = {}
        for r in rows: bypose.setdefault(r['startPose'], []).append(r)
        for p in sorted(bypose):
            rs = bypose[p]
            print('pose', p, 'n', len(rs), 'passed', sum(r['passed'] for r in rs), 'turns', [round(r['turns'],2) for r in rs], 'hitT', [r['hitTime'] for r in rs])
