import sys, json, time
sys.path.insert(0,'runtime')
import generate_hand_policies as G
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[f['factor'] for f in h['factors']] for h in rob['hands']}
    lib=G.load_library()
    hand='hand-3'; _i,buckets,subs=G.seed_groups(False); probe=G.strat_subset(buckets,3)
    holds=[1,2,3,4,5,6]; ks=[0.90,0.94,0.97,1.00,1.03,1.06,1.10]
    gs=[('id',[1,1,1,1,1]),('h2',list(lib[('base','hand-2')]['gain'])),('h5',list(lib[('base','hand-5')]['gain'])),('h1',list(lib[('base','hand-1')]['gain']))]
    cands=[]; labels=[]
    for hold in holds:
        for k in ks:
            for gn,g in gs:
                p=G.default_params(); p['hold']=hold; p['scales']=[k]*8; p['gain']=g
                cands.append(p); labels.append(f'h{hold}_k{k}_{gn}')
    t0=time.time()
    with G.EvalPool('base',hand,F[hand],workers=10) as pool:
        res=pool.eval(cands, seeds=probe, chunk=2)
        ranked=sorted([(G.rank_key(rows),i) for i,rows in enumerate(res)], reverse=True)
        print('probe_top:', [(int(k[0]),round(k[1],1),labels[i]) for k,i in ranked[:10]], f'({time.time()-t0:.1f}s)', flush=True)
        top=[i for _,i in ranked[:8]]
        full=pool.eval([cands[i] for i in top], seeds=G.SEEDS)
    for i,rows in zip(top,full):
        p=cands[i]; s=G.summarize(rows)
        print('  full',labels[i],s,flush=True)
        if s['passed']>0: json.dump(p, open(f'/tmp/penopt/h3short_{labels[i]}.json','w'))
