import argparse, json, sys, time
from pathlib import Path
from multiprocessing import Pool
ROOT = Path('/Users/penglingwei/Documents/heuristic-learning/pen-spin')
sys.path.insert(0, str(ROOT/'runtime'))
import robustness

def _task(t):
    return robustness._eval_chunk(t)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--policy', required=True)
    ap.add_argument('--hand', default='hand-1')
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--chunk', type=int, default=4)
    ap.add_argument('--seed-start', type=int, default=845230)
    ap.add_argument('--seed-count', type=int, default=128)
    a = ap.parse_args()
    robust = json.loads((ROOT/'data/robustness.json').read_text())
    factors = None
    if a.hand != 'nominal':
        h = next(h for h in robust['hands'] if h['id'] == a.hand)
        factors = [f['factor'] for f in h['factors']]
    seeds = list(range(a.seed_start, a.seed_start + a.seed_count))
    tasks = [(str(ROOT/'runtime/scene.npz'), str(Path(a.policy).resolve()), False, seeds[i:i+a.chunk], factors) for i in range(0, len(seeds), a.chunk)]
    t = time.time()
    rows = []
    with Pool(a.workers) as pool:
        for part in pool.imap_unordered(_task, tasks):
            rows.extend(part)
    rows.sort(key=lambda r: r['seed'])
    passed = sum(1 for r in rows if r['passed'])
    out = {'policy': str(a.policy), 'hand': a.hand, 'passed': passed, 'total': len(rows), 'rows': rows}
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, separators=(',', ':')))
    print(f'{a.hand} {Path(a.policy).name}: {passed}/{len(rows)} ({passed/len(rows):.1%}) in {time.time()-t:.1f}s')
