import sys, time, json
import numpy as np
sys.path.insert(0,'/tmp/penopt')
import harness, search
if __name__ == '__main__':
    b = int(sys.argv[1]) if len(sys.argv)>1 else 3
    seeds = search.BUCKET_SEEDS[b]
    base = search.CBASE[b].copy()
    rng = np.random.default_rng(42)
    cands=[]; labels=[]
    cands.append((base,b)); labels.append('base')
    for sigma in [0.005,0.01,0.02]:
        for k in range(5):
            cands.append((search.mutate_struct(base,rng,sigma), b)); labels.append(f'struct{sigma}_{k}')
    for sigma in [0.003,0.006,0.012]:
        for k in range(5):
            cands.append((search.mutate_full(base,rng,sigma), b)); labels.append(f'full{sigma}_{k}')
    t=time.time()
    with harness.Pool('hand-1', workers=10) as pool:
        res = harness.eval_dynamic(pool, cands, seeds=seeds, chunk=2)
    print('elapsed %.1fs'%(time.time()-t), 'n=',len(seeds))
    arr=[]
    for i,lab in enumerate(labels):
        rows=res[i]; s=search.summarize(rows); arr.append((s['score'],lab,s,rows))
    arr.sort(reverse=True, key=lambda x:x[0])
    for sc,lab,s,rows in arr:
        print(f"{lab:12s} passed={s['passed']} score={s['score']:6.1f} turns={s['turns']:5.1f} maxHit={s['maxHit']:4.1f} | " + ' '.join(f"{r[0]}:{'P' if r[1] else ''}{r[2]:.0f}t/{(r[5] if r[5] is not None else 60):.0f}s" for r in rows))
