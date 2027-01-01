import sys, time, json
import numpy as np
sys.path.insert(0,'/tmp/penopt')
import harness
SEEDS_BY_BUCKET={}
# compute bucket per seed from eye via baseline run
if __name__ == '__main__':
    P = harness.orig_P(); C0 = harness.init_C(P)
    rb = harness.ROBUST
    # bucket for seed: startPose in robustness rows
    for r in rb['hands'][0]['results']['base']['results']:
        SEEDS_BY_BUCKET.setdefault(r['startPose'],[]).append(r['seed'])
    rng = np.random.default_rng(1234)
    bucket = 4
    seeds = SEEDS_BY_BUCKET[bucket]
    print('bucket', bucket, 'seeds', len(seeds), seeds)
    cands=[(C0[bucket], bucket)]
    labels=['base']
    for sigma in [0.005,0.01,0.02,0.05,0.1]:
        for k in range(4):
            cands.append((C0[bucket] + rng.normal(0, sigma, C0[bucket].shape), bucket))
            labels.append(f's{sigma}_{k}')
    t=time.time()
    with harness.Pool('hand-1', workers=10) as pool:
        res = pool.eval(cands, seeds=seeds, maxtime=None)
    print('elapsed %.1fs'%(time.time()-t))
    for i,label in enumerate(labels):
        rows=res[i]
        passed=sum(r[1] for r in rows); turns=sum(r[2] for r in rows); maxhit=max((r[5] or 60) for r in rows)
        print(f'{label:10s} passed={passed} sumTurns={turns:6.1f} maxHit={maxhit:5.1f} turns={[round(r[2],1) for r in rows]}')
