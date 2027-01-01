import sys, json, time, itertools
sys.path.insert(0,'runtime')
import generate_hand_policies as G
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[f['factor'] for f in h['factors']] for h in rob['hands']}
    lib=G.load_library(); hand='hand-3'; _i,buckets,subs=G.seed_groups(False); probe=G.strat_subset(buckets,3)
    h5=list(lib[('base','hand-5')]['gain']); h2=list(lib[('base','hand-2')]['gain'])
    cands=[]; labels=[]
    # each finger gain either 0 (freeze/extend), 1.0, or reference
    opts=[0.0,1.0,1.5]
    for gv in itertools.product(opts, repeat=5):
        for hold in [6,10,14]:
            p=G.default_params(); p['hold']=hold; p['scales']=[0.96]*8; p['gain']=list(gv)
            cands.append(p); labels.append('grid_'+''.join(str(int(x)) for x in gv)+f'_h{hold}')
    # zero one/two fingers from hand-5 / hand-2 adjusted
    for refname,ref in [('h5',h5),('h2',h2)]:
        for mask in range(1,32):
            g=[0.0 if (mask>>fi)&1 else ref[fi] for fi in range(5)]
            for hold in [6,10,14]:
                p=G.default_params(); p['hold']=hold; p['scales']=[0.96]*8; p['gain']=g
                cands.append(p); labels.append(f'{refname}_mask{mask}_h{hold}')
    print('candidates',len(cands),flush=True)
    t0=time.time()
    with G.EvalPool('base',hand,F[hand],workers=10) as pool:
        res=pool.eval(cands, seeds=probe, chunk=2)
        ranked=sorted([(G.rank_key(rows),i) for i,rows in enumerate(res)], reverse=True)
        print('probe_top:', [(int(k[0]),round(k[1],1),labels[i]) for k,i in ranked[:10]], f'({time.time()-t0:.1f}s)', flush=True)
        top=[i for _,i in ranked[:10]]
        full=pool.eval([cands[i] for i in top], seeds=G.SEEDS)
    for i,rows in zip(top,full):
        s=G.summarize(rows); p=cands[i]
        print('  full',labels[i],s,'gain',p['gain'],flush=True)
        if s['passed']>0: json.dump(p, open(f'/tmp/penopt/h3freeze_{labels[i]}.json','w'))
