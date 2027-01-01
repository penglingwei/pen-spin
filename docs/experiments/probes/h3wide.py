import sys, json, time, copy, random
sys.path.insert(0,'runtime')
import generate_hand_policies as G
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[f['factor'] for f in h['factors']] for h in rob['hands']}
    lib=G.load_library()
    hand='hand-3'; _i,buckets,subs=G.seed_groups(False); probe=G.strat_subset(buckets,4)
    holds=[1,2,3,4,5,6,8,10,12,14,16,18,20,24,28,32,40,48]
    ks=[0.90,0.94,0.97,1.00,1.03,1.06,1.10]
    gsets=[('id',[1,1,1,1,1])]
    for nm in ['hand-1','hand-2','hand-4','hand-5']:
        if ('base',nm) in lib: gsets.append((nm,list(lib[('base',nm)]['gain'])))
    cands=[]; labels=[]
    for hold in holds:
        for k in ks:
            for gn,g in gsets:
                p=G.default_params(); p['hold']=hold; p['scales']=[k]*8; p['gain']=list(g)
                cands.append(p); labels.append(f'h{hold}_k{k}_{gn}')
    rng=random.Random(8080)
    for _ in range(300):
        p=G.default_params(); p['hold']=rng.choice(holds)
        k=rng.uniform(0.86,1.14); p['scales']=[k]*8
        if rng.random()<0.5:
            p['gain']=[rng.uniform(0.75,1.3) for _ in range(5)]
        else:
            gn,g=rng.choice(gsets); p['gain']=[x*rng.uniform(0.9,1.1) for x in g]
        if rng.random()<0.5:
            p['offset']=[rng.uniform(-0.3,0.3) for _ in range(22)]
        if rng.random()<0.4:
            q=rng.randrange(8); p['phase']=[6*q]*64
        cands.append(p); labels.append(f'rand_h{p["hold"]}')
    print('candidates',len(cands),flush=True)
    t0=time.time()
    with G.EvalPool('base',hand,F[hand],workers=10) as pool:
        res=pool.eval(cands, seeds=probe, chunk=2)
        ranked=sorted([(G.rank_key(rows),i) for i,rows in enumerate(res)], reverse=True)
        print('probe_top:', [(int(k[0]),round(k[1],1),labels[i]) for k,i in ranked[:10]], f'({time.time()-t0:.1f}s)', flush=True)
        top=[i for _,i in ranked[:10]]
        full=pool.eval([cands[i] for i in top], seeds=G.SEEDS)
    for i,rows in zip(top,full):
        p=cands[i]; s=G.summarize(rows)
        print('  full',labels[i],s,flush=True)
        if s['passed']>0:
            json.dump(p, open(f'/tmp/penopt/h3wide_{labels[i]}.json','w'))
