import sys, json, time, random
import numpy as np
sys.path.insert(0,'runtime')
import generate_hand_policies as G
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[float(f['factor']) for f in h['factors']] for h in rob['hands']}
    hand='hand-3'; raw0,P0=G._base_info('base'); P0=np.array(P0)
    old=json.load(open('data/hand-policies/base__hand-3.json'))['params']; g3=list(old['gain'])
    rng=np.random.default_rng(1010); cands=[]; labels=[]
    def add_table(P,k,hold,gain,tag):
        p=G.default_params(); p['table_override']=np.clip(P,-2.2,2.2).tolist(); p['scales']=[k]*8; p['gain']=list(gain); p['hold']=hold; p['holds']=[hold]*8
        cands.append(p); labels.append(tag)
    def add_loop(loop,tag):
        p={'hold':6,'scales':[1.0]*8,'gain':[1.0]*5,'bucket_gain':[[1.0]*5 for _ in range(8)],
           'sub_gain':[[1.0]*5 for _ in range(64)],'sub_scale':[1.0]*64,'phase':[0]*64,'loop_override':np.clip(loop,-2.2,2.2).round(6).tolist()}
        cands.append(p); labels.append(tag)
    # A: Gaussian pose-table perturbations
    for i in range(300):
        sig=rng.choice([0.06,0.10,0.15,0.22,0.32,0.45]); P=P0+rng.normal(0,sig,P0.shape)
        k=float(rng.choice([0.9,0.94,0.97,1.0,1.03,1.06])); hold=int(rng.choice([5,6,8,10,12]))
        add_table(P,k,hold,g3,f'gauss{i}_s{sig}_k{k}_h{hold}')
    # B: random 2/4-pose loops from perturbed rows
    for i in range(150):
        npose=int(rng.choice([2,3,4])); rows=[np.clip(P0[rng.integers(8)]+rng.normal(0,0.25,22),-2.2,2.2) for _ in range(npose)]
        holds=[int(rng.integers(4,13)) for _ in range(npose)]
        loop=np.array([rows[k] for k in range(npose) for _ in range(holds[k])])
        add_loop(loop,f'kf{i}_n{npose}')
    # C: smooth random Fourier loops
    T=np.arange(48)
    for i in range(150):
        L=int(rng.choice([24,32,36,48,60,72])); tt=np.linspace(0,1,L,endpoint=False)
        base=P0.mean(axis=0)+rng.normal(0,0.15,22)
        loop=np.tile(base,(L,1)).astype(float)
        for f in [1,2,3]:
            amp=rng.normal(0,0.18,22); ph=rng.uniform(0,6.28,22)
            loop+=amp[None,:]*np.sin(2*np.pi*f*tt[:,None]+ph[None,:])
        add_loop(loop,f'four{i}_L{L}')
    print('candidates',len(cands),flush=True)
    t0=time.time(); seeds8=[845232,845318,845235,845266,845245,845355,845286,845260]
    with G.EvalPool('base',hand,F[hand],workers=10) as pool:
        res=pool.eval(cands, seeds=[845232], chunk=2)
        ranked=sorted([(rows[0][2], rows[0][3] or 0, i) for i,rows in enumerate(res)], reverse=True)
        print('seed845232 top:', [(round(a,2),round(b,2),labels[i]) for a,b,i in ranked[:15]], f'({time.time()-t0:.1f}s)',flush=True)
        top=[i for _,_,i in ranked[:16]]
        pres=pool.eval([cands[i] for i in top], seeds=seeds8, chunk=2)
        pr=sorted([(G.rank_key(rows),i,rows) for i,rows in zip(top,pres)], key=lambda x:x[0], reverse=True)
        print('8-seed top:', [(int(k[0]),round(k[1],1),labels[i]) for k,i,_ in pr[:6]],flush=True)
        for k,i,rows in pr[:3]:
            print('  turns:', [round(r[2],2) for r in rows], labels[i], flush=True)
