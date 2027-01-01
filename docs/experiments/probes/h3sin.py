import sys, json, time, random, math
import numpy as np
sys.path.insert(0,'runtime')
import generate_hand_policies as G
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[f['factor'] for f in h['factors']] for h in rob['hands']}
    hand='hand-3'; _i,buckets,subs=G.seed_groups(False); probe=G.strat_subset(buckets,3)
    _raw,P=G._base_info('base')
    P=np.array(P)
    bases=[('mean',P.mean(axis=0)),('pose0',P[0]),('pose3',P[3]),('zero',np.zeros(22))]
    FG=[(0,1,2,3),(4,5,6,7,8),(9,10,11,12),(13,14,15,16),(17,18,19,20,21)]
    rng=random.Random(2027)
    cands=[]; labels=[]
    for i in range(600):
        bn,base=rng.choice(bases)
        T=48; f=rng.choice([1,2,3,4]); t=np.arange(T)
        loop=np.tile(base,(T,1)).astype(float)
        if i<400:
            # per-finger sinusoid
            for fi,js in enumerate(FG):
                A=rng.uniform(-0.9,0.9); phi=rng.uniform(0,2*math.pi)
                loop[:,js]+= (A*np.sin(2*math.pi*f*t/T+phi))[:,None]
            labels.append(f'{bn}_f{f}_sin')
        else:
            # two-group alternating + per-finger offset
            g1=[0,1,2]; g2=[3,4]
            A=rng.uniform(0.2,0.9); phi=rng.uniform(0,2*math.pi)
            for fi in g1:
                js=FG[fi]; loop[:,js]+=(A*np.sin(2*math.pi*f*t/T+phi))[:,None]
            for fi in g2:
                js=FG[fi]; loop[:,js]+=(-A*np.sin(2*math.pi*f*t/T+phi))[:,None]
            for fi in range(5):
                js=FG[fi]; loop[:,js]+=rng.uniform(-0.5,0.5)
            labels.append(f'{bn}_f{f}_alt')
        p={'hold':6,'scales':[1.0]*8,'gain':[1.0]*5,'bucket_gain':[[1.0]*5 for _ in range(8)],
           'sub_gain':[[1.0]*5 for _ in range(64)],'sub_scale':[1.0]*64,'phase':[0]*64,
           'loop_override':np.round(loop,6).tolist()}
        cands.append(p)
    print('candidates',len(cands),flush=True)
    t0=time.time()
    with G.EvalPool('base',hand,F[hand],workers=10) as pool:
        res=pool.eval(cands, seeds=probe, chunk=2)
        ranked=sorted([(G.rank_key(rows),i) for i,rows in enumerate(res)], reverse=True)
        print('probe_top:', [(int(k[0]),round(k[1],1),labels[i]) for k,i in ranked[:10]], f'({time.time()-t0:.1f}s)', flush=True)
        top=[i for _,i in ranked[:10]]
        full=pool.eval([cands[i] for i in top], seeds=G.SEEDS)
    for i,rows in zip(top,full):
        s=G.summarize(rows); print('  full',labels[i],s,flush=True)
        if s['passed']>0: json.dump(cands[i], open(f'/tmp/penopt/h3sin_{labels[i]}_{i}.json','w'))
