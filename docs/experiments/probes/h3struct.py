import sys, json, time, random
sys.path.insert(0,'runtime')
import generate_hand_policies as G
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[float(f['factor']) for f in h['factors']] for h in rob['hands']}
    lib=G.load_library(); hand='hand-3'; _i,buckets,subs=G.seed_groups(False); probe=G.strat_subset(buckets,2)
    refs=[(nm,list(lib[('base',nm)]['gain'])) for nm in ['hand-5','hand-2','hand-1','hand-4'] if ('base',nm) in lib]
    rng=random.Random(4242)
    mids=[0.6,0.75,0.9,1.0,1.15,1.3,1.5,1.8,2.2]; thumbs=[0.0,0.25,0.5,0.75,1.0,1.25,1.5]; idxs=[0.8,0.9,1.0,1.1,1.25]
    cands=[]; labels=[]
    for i in range(450):
        nm,g0=rng.choice(refs); g=list(g0)
        g[2]=g0[2]*rng.choice(mids)   # middle
        g[4]=g0[4]*rng.choice(thumbs) # thumb
        g[0]=g0[0]*rng.choice(idxs)   # index
        g[1]=g0[1]*rng.choice([0.85,1.0,1.15])
        g[3]=g0[3]*rng.choice([0.85,1.0,1.15])
        if rng.random()<0.25: g[rng.randrange(5)]*=-1
        p=G.default_params(); p['gain']=g
        p['hold']=rng.choice([6,10,12,14,16]); p['holds']=[p['hold']]*8
        if rng.random()<0.5:
            p['holds']=[max(1,p['hold']+rng.choice([-2,-1,0,0,1,2])) for _ in range(8)]
        p['scales']=[rng.choice([0.94,0.97,1.0,1.03,1.06])]*8
        cands.append(p); labels.append(f'{nm}_m{rng.randint(0,8)}_{i}')
    print('candidates',len(cands),flush=True)
    t0=time.time()
    with G.EvalPool('base',hand,F[hand],workers=2) as pool:
        res=pool.eval(cands, seeds=probe, chunk=2)
        ranked=sorted([(G.rank_key(rows),i) for i,rows in enumerate(res)], reverse=True)
        print('probe_top:', [(int(k[0]),round(k[1],1),labels[i]) for k,i in ranked[:8]], f'({time.time()-t0:.1f}s)', flush=True)
        top=[i for _,i in ranked[:6]]
        full=pool.eval([cands[i] for i in top], seeds=G.SEEDS)
    for i,rows in zip(top,full):
        p=cands[i]; s=G.summarize(rows)
        print('  full',labels[i],s,'gain',[round(x,2) for x in p['gain']],'hold',p['hold'],'k',p['scales'][0],flush=True)
        if s['passed']>0: json.dump(p, open(f'/tmp/penopt/h3struct_{i}.json','w'))
