import sys, json, time, argparse
import numpy as np
sys.path.insert(0,'/tmp/penopt')
import harness, fast, buckets, policy_model, search

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--params', default='/tmp/penopt/params_best.json')
    ap.add_argument('--rows', default='/tmp/penopt/iter2_rows.json')
    ap.add_argument('--rotations', default='0,1,2,3,4,5,6,7')
    ap.add_argument('--all-seeds', action='store_true')
    a = ap.parse_args()
    params = json.load(open(a.params))
    C = policy_model.full_C(params)
    E = buckets.eye_table('hand-1')
    rows = json.load(open(a.rows))['rows']
    if a.all_seeds:
        seeds = [r['seed'] for r in rows]
    else:
        seeds = [r['seed'] for r in rows if not r['passed']]
    rots = [int(x) for x in a.rotations.split(',')]
    tasks = []
    meta = {}
    cid = 0
    for seed in seeds:
        eye = E[seed]
        q = fast.base_phase(eye) % 48
        b = int(q / 6)
        r = q - 6 * b
        for rot in rots:
            Crot = np.roll(C[b], -rot, axis=0)
            tasks.append((cid, Crot, [seed], b, None))
            meta[cid] = (seed, b, rot, round(r, 2))
            cid += 1
    t = time.time()
    with harness.Pool('hand-1', workers=10) as pool:
        rows_out = {}
        for i, rr in pool.pool.imap_unordered(harness._eval_one, tasks):
            rows_out[i] = rr[0]
    passes = {}
    for i, (seed, b, rot, r) in meta.items():
        r0 = rows_out[i]
        if r0[1]:
            passes.setdefault(seed, []).append((rot, r0[2]))
        print(f"seed {seed} b{b} r{r} rot{rot}: {'PASS' if r0[1] else 'fail'} {r0[2]:.1f}t hit{r0[5]}", flush=True)
    print('=== summary', len(seeds), 'seeds;', 'seeds passing with some rotation:', len(passes))
    for s, v in sorted(passes.items()):
        print(' ', s, v)
    print('elapsed %.1fs' % (time.time()-t))
