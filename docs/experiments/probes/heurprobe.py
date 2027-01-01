import sys, json, time
import numpy as np
sys.path.insert(0,'runtime')
import generate_hand_policies as G
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:np.array([f['factor'] for f in h['factors']]) for h in rob['hands']}
    FL={k:[float(x) for x in v] for k,v in F.items()}
    FG=[[0,1,2,3],[4,5,6,7,8],[9,10,11,12],[13,14,15,16],[17,18,19,20,21]]
    lib=G.load_library()
    refs=[('hand1',lib[('base','hand-1')]),('hand2',G.load_ckpt('base','hand-2')['params'])]
    KGRID=[0.90,0.94,0.97,1.00,1.03,1.06,1.10]
    for hand in ['hand-3','hand-4']:
        t0=time.time(); m_t=np.array([F[hand][FG[f]].mean() for f in range(5)])
        cands=[]; labels=[]
        def add(p,label):
            cands.append(p); labels.append(label)
        for rname,rp in refs:
            m_r=np.array([F['hand-2' if rname=='hand2' else 'hand-1'][FG[f]].mean() for f in range(5)])
            ratio=m_t/m_r; kref=float(np.mean(rp['scales']))
            for alpha in [-2,-1,0,1,2]:
                for km in [0.95,1.0,1.05,1.10]:
                    p=G.default_params(); p['scales']=[kref*km]*8
                    p['gain']=[float(rp['gain'][f]*(ratio[f]**alpha)) for f in range(5)]
                    add(p,f'{rname}_a{alpha}_k{km}')
        for alpha in [-2,-1.5,-1,-0.5,0.5,1,1.5,2]:
            for k in KGRID:
                p=G.default_params(); p['scales']=[k]*8
                p['gain']=[float(m_t[f]**alpha) for f in range(5)]
                add(p,f'geom_a{alpha}_k{k}')
        for alpha in [-2,-1.5,-1,-0.5,0.5,1,1.5,2]:
            for k in KGRID:
                p=G.default_params(); p['scales']=[k]*8
                p['gain']=[float(m_t[f]**alpha) for f in range(5)]
                add(p,f'geom_a{alpha}_k{k}')
        _info,buckets,subs=G.seed_groups(False)
        probe=G.strat_subset(buckets,4)
        with G.EvalPool('base',hand,FL[hand],workers=10) as pool:
            res=pool.eval(cands, seeds=probe, chunk=2)
            ranked=sorted([(G.rank_key(rows),i) for i,rows in enumerate(res)], reverse=True)
            print(f'{hand} probe_top:', [(int(k[0]),round(k[1],1),labels[i]) for k,i in ranked[:8]], f'({time.time()-t0:.1f}s)', flush=True)
            top=[i for _,i in ranked[:8]]
            full=pool.eval([cands[i] for i in top], seeds=G.SEEDS)
        for i,rows in zip(top,full):
            print('  full',labels[i],G.summarize(rows),flush=True)
