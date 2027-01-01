import sys, json, time
import numpy as np
sys.path.insert(0,'runtime')
import generate_hand_policies as G
def encode(P):
    return ''.join(chr((round(float(P[p][j])/0.014)+101)%226) for j in range(22) for p in range(8))
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[float(f['factor']) for f in h['factors']] for h in rob['hands']}
    lib=G.load_library(); hand='hand-3'; _i,buckets,subs=G.seed_groups(False); probe=G.strat_subset(buckets,3)
    tables=[('ik_prev',np.load('/tmp/penopt/Pik_hand3.npy')),('ik_tip',np.load('/tmp/penopt/Pik_tip_hand3.npy'))]
    gs=[('id',[1.0]*5)]+[(nm,lib[('base',nm)]['gain']) for nm in ['hand-2','hand-5'] if ('base',nm) in lib]
    t0=time.time()
    for tname,P in tables:
        raw=encode(P); text="for c in'"+raw+"'[int"
        cands=[]; labels=[]
        for k in [0.94,0.97,1.0,1.03]:
            for hold in [6,12,14]:
                for gn,g in gs:
                    p=G.default_params(); p['hold']=hold; p['holds']=[hold]*8; p['scales']=[k]*8; p['gain']=list(g)
                    cands.append(p); labels.append(f'{tname}_h{hold}_k{k}_{gn}')
        with G.EvalPool('base',hand,F[hand],workers=10,table_text=text) as pool:
            res=pool.eval(cands, seeds=probe, chunk=2)
            ranked=sorted([(G.rank_key(rows),i) for i,rows in enumerate(res)], reverse=True)
            print(f'{tname} probe_top:', [(int(k[0]),round(k[1],1),labels[i]) for k,i in ranked[:8]], f'({time.time()-t0:.1f}s)', flush=True)
            top=[i for _,i in ranked[:5]]
            full=pool.eval([cands[i] for i in top], seeds=G.SEEDS)
        for i,rows in zip(top,full):
            s=G.summarize(rows); print('  full',labels[i],s,flush=True)
            if s['passed']>0:
                json.dump({'table':encode(P),'params':cands[i],'label':labels[i]}, open(f'/tmp/penopt/ik_pass_{tname}.json','w'))
