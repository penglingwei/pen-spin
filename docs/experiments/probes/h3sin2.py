import sys, json, time, random, math
import numpy as np
sys.path.insert(0,'runtime')
import generate_hand_policies as G
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[float(f['factor']) for f in h['factors']] for h in rob['hands']}
    hand='hand-3'; _i,buckets,subs=G.seed_groups(False); probe=G.strat_subset(buckets,2); S0=[845232]
    P0=np.array(G._base_info('base')[1]); FG=[(0,1,2,3),(4,5,6,7,8),(9,10,11,12),(13,14,15,16),(17,18,19,20,21)]
    rng=random.Random(2027); sc=[]; sl=[]
    for i in range(300):
        base=P0.mean(axis=0) if rng.random()<0.7 else P0[rng.randrange(8)]
        loop=np.tile(base,(48,1)).astype(float); f=rng.choice([1,2,3,4]); t=np.arange(48)
        for fi,js in enumerate(FG):
            A=rng.uniform(-0.9,0.9); phi=rng.uniform(0,6.28)
            loop[:,js]+=(A*np.sin(2*math.pi*f*t/48+phi))[:,None]
        if rng.random()<0.4:
            loop[:,FG[4]]=loop[:,FG[4]]*0.5+rng.uniform(0.2,0.8)
        p={'hold':6,'scales':[1.0]*8,'gain':[1.0]*5,'bucket_gain':[[1.0]*5 for _ in range(8)],
           'sub_gain':[[1.0]*5 for _ in range(64)],'sub_scale':[1.0]*64,'phase':[0]*64,
           'loop_override':np.round(loop,6).tolist()}
        sc.append(p); sl.append(f'sin{i}_f{f}')
    t0=time.time()
    with G.EvalPool('base',hand,F[hand],workers=4) as pool:
        res=pool.eval(sc, seeds=S0, chunk=2)
        ranked=sorted([(rows[0][2], i) for i,rows in enumerate(res)], reverse=True)
        print('single-seed top:', [(round(a,2),sl[i]) for a,i in ranked[:8]], f'({time.time()-t0:.1f}s)', flush=True)
        top=[i for _,i in ranked[:16]]
        pres=pool.eval([sc[i] for i in top], seeds=probe, chunk=2)
        pr=sorted([(G.rank_key(rows),i) for i,rows in zip(top,pres)], reverse=True)
        print('probe16 top:', [(int(k[0]),round(k[1],1),sl[i]) for k,i in pr[:6]], flush=True)
        ft=[i for _,i in pr[:3]]
        fres=pool.eval([sc[i] for i in ft], seeds=G.SEEDS, chunk=2)
    for i,rows in zip(ft,fres):
        s=G.summarize(rows); print('  full',sl[i],s,flush=True)
        if s['passed']>0: json.dump(sc[i], open(f'/tmp/penopt/h3sin2_pass_{i}.json','w'))
