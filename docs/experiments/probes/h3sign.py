import sys, json, time, itertools
sys.path.insert(0,'runtime')
import generate_hand_policies as G
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[f['factor'] for f in h['factors']] for h in rob['hands']}
    lib=G.load_library(); hand='hand-3'; _i,buckets,subs=G.seed_groups(False); probe=G.strat_subset(buckets,3)
    refs={'ones':[1.0]*5,'h2':list(lib[('base','hand-2')]['gain']),'h5':list(lib[('base','hand-5')]['gain']),'h1':list(lib[('base','hand-1')]['gain'])}
    cands=[]; labels=[]
    for signs in itertools.product([1,-1], repeat=5):
        for rn,g in refs.items():
            for hold in [6,10,14,18]:
                for k in [0.94,1.0,1.06]:
                    p=G.default_params(); p['hold']=hold; p['scales']=[k]*8
                    p['gain']=[signs[i]*g[i] for i in range(5)]
                    cands.append(p); labels.append(f'sign{signs}_{rn}_h{hold}_k{k}')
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
        print('  full',labels[i],s,'gain',[round(x,2) for x in p['gain']],flush=True)
        if s['passed']>0: json.dump(p, open(f'/tmp/penopt/h3sign_{labels[i]}.json','w'))
