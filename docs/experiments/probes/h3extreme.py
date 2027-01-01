import sys, json, time, random, copy
sys.path.insert(0,'runtime')
import generate_hand_policies as G
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[f['factor'] for f in h['factors']] for h in rob['hands']}
    lib=G.load_library()
    hand='hand-3'; _i,buckets,subs=G.seed_groups(False); probe=G.strat_subset(buckets,3)
    rng=random.Random(161803)
    vals=[0.2,0.35,0.5,0.65,0.8,0.92,1.0,1.1,1.25,1.5,1.8,2.2,2.8,3.5]
    holds=[3,4,5,6,8,10,12,14,16,20,24,30]
    cands=[]; labels=[]
    for i in range(700):
        p=G.default_params()
        p['hold']=rng.choice(holds)
        p['scales']=[rng.uniform(0.82,1.18)]*8
        if i<350:
            p['gain']=[rng.choice(vals) for _ in range(5)]
        elif i<550:
            gn,g=rng.choice([('h2',lib[('base','hand-2')]['gain']),('h5',lib[('base','hand-5')]['gain']),('h1',lib[('base','hand-1')]['gain'])])
            p['gain']=[x*rng.choice([0.3,0.5,0.7,1.0,1.4,2.0]) for x in g]
        else:
            p['gain']=[rng.choice(vals) for _ in range(5)]
            p['offset']=[rng.uniform(-0.6,0.6) for _ in range(22)]
        if rng.random()<0.4:
            q=rng.randrange(8); p['phase']=[6*q]*64
        labels.append(f'x{i}_h{p["hold"]}'); cands.append(p)
    # thick-table variants with hand-5 / hand-2 params
    rawT,_PT=G._base_info('thick-adj')
    thick_text="for c in'"+rawT+"'[int"
    t0=time.time()
    with G.EvalPool('base',hand,F[hand],workers=10) as pool:
        res=pool.eval(cands, seeds=probe, chunk=2)
        ranked=sorted([(G.rank_key(rows),i) for i,rows in enumerate(res)], reverse=True)
        print('probe_top:', [(int(k[0]),round(k[1],1),labels[i]) for k,i in ranked[:10]], f'({time.time()-t0:.1f}s)', flush=True)
        top=[i for _,i in ranked[:10]]
        full=pool.eval([cands[i] for i in top], seeds=G.SEEDS)
    for i,rows in zip(top,full):
        p=cands[i]; s=G.summarize(rows)
        print('  full',labels[i],s,'k',round(p['scales'][0],2),'gains',[round(x,2) for x in p['gain']],flush=True)
        if s['passed']>0: json.dump(p, open(f'/tmp/penopt/h3ext_{labels[i]}.json','w'))
    # thick table probe separately
    tc=[]; tl=[]
    for hold in holds:
        for k in [0.90,0.94,0.97,1.0,1.03,1.06]:
            for gn,g in [('h2',lib[('base','hand-2')]['gain']),('h5',lib[('base','hand-5')]['gain'])]:
                p=G.default_params(); p['hold']=hold; p['scales']=[k]*8; p['gain']=list(g); tc.append(p); tl.append(f'thick_h{hold}_k{k}_{gn}')
    with G.EvalPool('base',hand,F[hand],workers=10,table_text=thick_text) as pool:
        res=pool.eval(tc, seeds=probe, chunk=2)
        ranked=sorted([(G.rank_key(rows),i) for i,rows in enumerate(res)], reverse=True)
        print('thick-table probe_top:', [(int(k[0]),round(k[1],1),tl[i]) for k,i in ranked[:6]], f'({time.time()-t0:.1f}s)', flush=True)
        top=[i for _,i in ranked[:5]]
        full=pool.eval([tc[i] for i in top], seeds=G.SEEDS)
    for i,rows in zip(top,full):
        print('  thick full',tl[i],G.summarize(rows),flush=True)
        if G.summarize(rows)['passed']>0: json.dump(tc[i], open(f'/tmp/penopt/h3thick_{tl[i]}.json','w'))
