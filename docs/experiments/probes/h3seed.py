import sys, json, time, random, itertools, math
import numpy as np
sys.path.insert(0,'runtime')
import generate_hand_policies as G
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[float(f['factor']) for f in h['factors']] for h in rob['hands']}
    lib=G.load_library(); hand='hand-3'; _i,buckets,subs=G.seed_groups(False)
    S0=[845232]; probe=G.strat_subset(buckets,2)
    refs=[(nm,list(lib[('base',nm)]['gain'])) for nm in ['hand-5','hand-2','hand-1','hand-4'] if ('base',nm) in lib]
    rng=random.Random(999)
    mids=[0.6,0.75,0.9,1.0,1.15,1.3,1.5,1.8,2.2]; thumbs=[0.0,0.25,0.5,0.75,1.0,1.25,1.5]; idxs=[0.8,0.9,1.0,1.1,1.25]
    cands=[]; labels=[]
    for i in range(600):
        nm,g0=rng.choice(refs); g=list(g0)
        g[2]=g0[2]*rng.choice(mids); g[4]=g0[4]*rng.choice(thumbs); g[0]=g0[0]*rng.choice(idxs)
        g[1]=g0[1]*rng.choice([0.85,1.0,1.15]); g[3]=g0[3]*rng.choice([0.85,1.0,1.15])
        if rng.random()<0.3: g[rng.randrange(5)]*=-1
        p=G.default_params(); p['gain']=g; p['hold']=rng.choice([6,10,12,14,16]); p['holds']=[p['hold']]*8
        if rng.random()<0.5: p['holds']=[max(1,p['hold']+rng.choice([-2,-1,0,0,1,2])) for _ in range(8)]
        p['scales']=[rng.choice([0.94,0.97,1.0,1.03,1.06])]*8
        if rng.random()<0.3: p['offset']=[rng.gauss(0,0.12) for _ in range(22)]
        cands.append(p); labels.append(f'struct{i}_{nm}')
    # freeze masks on refs
    for nm,g0 in refs:
        for mask in range(1,32):
            if mask & (mask-1) > 8: continue
            g=[0.0 if (mask>>fi)&1 else g0[fi] for fi in range(5)]
            for hold in (6,12,14):
                p=G.default_params(); p['gain']=g; p['hold']=hold; p['holds']=[hold]*8; p['scales']=[0.97]*8
                cands.append(p); labels.append(f'freeze_{nm}_{mask}_h{hold}')
    print('base-table candidates',len(cands),flush=True)
    t0=time.time()
    def screen(cands, labels, table_text=None):
        kw={'workers':4}
        if table_text: kw['table_text']=table_text
        with G.EvalPool('base',hand,F[hand],**kw) as pool:
            res=pool.eval(cands, seeds=S0, chunk=2)
            ranked=sorted([(rows[0][2], rows[0][3] or 0, i) for i,rows in enumerate(res)], reverse=True)
            print(f'single-seed screen top:', [(round(a,2),round(b,2),labels[i]) for a,b,i in ranked[:10]], f'({time.time()-t0:.1f}s)', flush=True)
            # expand top 16 on 16-seed probe
            top=[i for _,_,i in ranked[:16]]
            pres=pool.eval([cands[i] for i in top], seeds=probe, chunk=2)
            pr=sorted([(G.rank_key(rows), i, rows) for i,rows in zip(top,pres)], reverse=True)
            print('probe16 top:', [(int(k[0]),round(k[1],1),labels[i]) for k,i,_ in pr[:8]], flush=True)
            ftop=[i for _,i,_ in pr[:5]]
            fres=pool.eval([cands[i] for i in ftop], seeds=G.SEEDS, chunk=2)
        out=[]
        for i,rows in zip(ftop,fres):
            s=G.summarize(rows); out.append((s,labels[i],cands[i]))
            print('  full',labels[i],s,flush=True)
            if s['passed']>0: json.dump(cands[i], open(f'/tmp/penopt/h3seed_pass_{labels[i]}.json','w'))
        return out
    screen(cands,labels)
    # ik_tip table
    Pik=np.load('/tmp/penopt/Pik_tip_hand3.npy')
    raw=''.join(chr((round(float(Pik[p][j])/0.014)+101)%226) for j in range(22) for p in range(8))
    text="for c in'"+raw+"'[int"
    tc=[]; tl=[]
    for k in [0.94,0.97,1.0,1.03,1.06]:
        for hold in (6,10,12,14,16):
            for nm,g in refs:
                p=G.default_params(); p['gain']=list(g); p['hold']=hold; p['holds']=[hold]*8; p['scales']=[k]*8
                tc.append(p); tl.append(f'iktip_{nm}_h{hold}_k{k}')
    screen(tc,tl,text)
    # sinusoidal custom loops on single seed
    P0=np.array(G._base_info('base')[1]); FG=[(0,1,2,3),(4,5,6,7,8),(9,10,11,12),(13,14,15,16),(17,18,19,20,21)]
    sc=[]; sl=[]
    for i in range(200):
        base=P0.mean(axis=0) if rng.random()<0.7 else P0[rng.randrange(8)]
        loop=np.tile(base,(48,1)).astype(float); f=rng.choice([1,2,3,4]); t=np.arange(48)
        for fi,js in enumerate(FG):
            A=rng.uniform(-0.9,0.9); phi=rng.uniform(0,6.28)
            loop[:,js]+=(A*np.sin(2*math.pi*f*t/48+phi))[:,None]
        p={'hold':6,'scales':[1.0]*8,'gain':[1.0]*5,'bucket_gain':[[1.0]*5 for _ in range(8)],
           'sub_gain':[[1.0]*5 for _ in range(64)],'sub_scale':[1.0]*64,'phase':[0]*64,
           'loop_override':np.round(loop,6).tolist()}
        sc.append(p); sl.append(f'sin{i}_f{f}')
    screen(sc,sl)
