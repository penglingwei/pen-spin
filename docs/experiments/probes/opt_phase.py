import sys, json, time, argparse
import numpy as np
sys.path.insert(0,'/tmp/penopt')
import harness, fast, buckets, policy_model, search

def sub_of(eye, b, nsplit=2):
    """sub-bucket index within original bucket b. nsplit=2: eye[3] sign."""
    if nsplit == 2:
        return b*2 + (1 if eye[3] >= 0 else 0)
    if nsplit == 4:
        # sign(e3) x height half (e2 threshold per bucket median later; use fixed 0.228)
        return b*4 + (1 if eye[3] >= 0 else 0)*2 + (1 if eye[2] >= 0.228 else 0)
    if nsplit == 8:
        hb = 0 if eye[2] < 0.214 else (1 if eye[2] < 0.228 else (2 if eye[2] < 0.240 else 3))
        return b*8 + (1 if eye[3] >= 0 else 0)*4 + hb
    raise ValueError

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--params', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--nsplit', type=int, default=2)
    a = ap.parse_args()
    params = json.load(open(a.params))
    C = policy_model.full_C(params)
    E = buckets.eye_table('hand-1')
    groups = {}
    for s in harness.SEEDS:
        eye = E[s]
        q = fast.base_phase(eye) % 48
        b = int(q / 6)
        sub = sub_of(eye, b, a.nsplit)
        groups.setdefault(sub, []).append(s)
    for k in groups: groups[k].sort()
    tasks=[]; meta={}; cid=0
    for sub, seeds in sorted(groups.items()):
        b = sub // a.nsplit
        for q in range(8):
            T = np.roll(C[b], -q, axis=0)
            tasks.append((cid, T, seeds, b, None))
            meta[cid] = (sub, b, q, seeds)
            cid += 1
    t = time.time()
    with harness.Pool('hand-1', workers=10) as pool:
        res = {}
        for i, rows in pool.pool.imap_unordered(harness._eval_one, tasks):
            res[i] = rows
    best = {}
    for sub, seeds in sorted(groups.items()):
        b = sub // a.nsplit
        cands=[]
        for q in range(8):
            i = next(k for k,v in meta.items() if v[0]==sub and v[2]==q)
            rows = res[i]; sc = search.score_rows(rows); s = search.summarize(rows)
            cands.append((sc, s['passed'], q, rows))
        cands.sort(key=lambda x: -x[0])
        cur = next(c for c in cands if c[2]==0)
        best[sub] = cands[0]
        print(f'sub{sub} (b{b}, n={len(seeds)}): cur q0 score={cur[0]:.0f} pass={cur[1]} | best q{cands[0][2]} score={cands[0][0]:.0f} pass={cands[0][1]} | top q={[c[2] for c in cands[:3]]}', flush=True)
    total = sum(v[1] for v in best.values())
    cur_total = 0
    for sub, seeds in sorted(groups.items()):
        i = next(k for k,v in meta.items() if v[0]==sub and v[2]==0)
        cur_total += sum(1 for r in res[i] if r[1])
    print(f'current(q0) total passes: {cur_total}; best-per-sub total: {total}; elapsed {time.time()-t:.1f}s', flush=True)
    out = {'nsplit': a.nsplit, 'phase': {str(k): int(v[2]) for k,v in best.items()}, 'best_passes': total, 'cur_passes': cur_total, 'groups': {str(k): v for k,v in groups.items()}}
    json.dump(out, open(a.out,'w'))
