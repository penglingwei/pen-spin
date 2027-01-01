import sys, json, time, random
import numpy as np
sys.path.insert(0,'runtime')
import generate_hand_policies as G
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[f['factor'] for f in h['factors']] for h in rob['hands']}
    FG=[[0,1,2,3],[4,5,6,7,8],[9,10,11,12],[13,14,15,16],[17,18,19,20,21]]
    rng=random.Random(314159)
    for hand in ['hand-3','hand-4']:
        t0=time.time(); _i,buckets,subs=G.seed_groups(False); probe=G.strat_subset(buckets,3)
        cands=[]; labels=[]
        fv=np.array(F[hand]); means=np.array([fv[FG[f]].mean() for f in range(5)])
        # wave A: per-finger offsets + gains + k
        for w in range(180):
            p=G.default_params(); k=rng.uniform(0.86,1.14); p['scales']=[k]*8
            p['gain']=[rng.uniform(0.82,1.22) for _ in range(5)]
            offs=[rng.uniform(-0.45,0.45) for _ in range(5)]
            p['offset']=[offs[G.FINGER_OF_JOINT[j]] for j in range(22)]
            if rng.random()<0.5:
                q=rng.randrange(8); p['phase']=[6*q]*64
            labels.append('A'); cands.append(p)
        # wave B: per-finger offsets with geometry sign, k grid
        for sgn in [-1,1]:
            for beta in [0.5,1.0,1.5,2.0,3.0]:
                for k in [0.90,0.94,0.97,1.0,1.03,1.06]:
                    p=G.default_params(); p['scales']=[k]*8
                    offs=[float(sgn*beta*(m-1.0)) for m in means]
                    p['offset']=[offs[G.FINGER_OF_JOINT[j]] for j in range(22)]
                    labels.append(f'geom{sgn}_{beta}_{k}'); cands.append(p)
        # wave C: per-joint offsets around mean sign
        for w in range(80):
            p=G.default_params(); k=rng.uniform(0.88,1.12); p['scales']=[k]*8
            offs=[rng.uniform(-0.35,0.35) for _ in range(22)]
            p['gain']=[1.0]*5; p['offset']=offs
            labels.append('C'); cands.append(p)
        with G.EvalPool('base',hand,F[hand],workers=10) as pool:
            res=pool.eval(cands, seeds=probe, chunk=2)
            ranked=sorted([(G.rank_key(rows),i) for i,rows in enumerate(res)], reverse=True)
            print(f'{hand} probe_top:', [(int(k[0]),round(k[1],1),labels[i]) for k,i in ranked[:8]], f'({time.time()-t0:.1f}s)', flush=True)
            top=[i for _,i in ranked[:8]]
            full=pool.eval([cands[i] for i in top], seeds=G.SEEDS)
        for i,rows in zip(top,full):
            p=cands[i]
            print('  full',labels[i],G.summarize(rows),'k',round(p['scales'][0],2),'gains',[round(x,2) for x in p['gain']],'off',[round(p['offset'][j],2) for j in [0,4,9,13,17]],'q',p['phase'][0]//6, flush=True)
            if G.summarize(rows)['passed']>0:
                json.dump(p, open(f'/tmp/penopt/off_{hand}_{i}.json','w'))
