import sys, json, time, runpy
import numpy as np
sys.path.insert(0,'runtime')
import generate_hand_policies as G
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[float(f['factor']) for f in h['factors']] for h in rob['hands']}
    hand='hand-3'; fac=np.array(F['hand-3'])
    raw0,P0=G._base_info('base'); P0=np.array(P0)
    old=json.load(open('data/hand-policies/base__hand-3.json'))['params']
    g3=list(old['gain']); g5=list(G.load_library()[('base','hand-5')]['gain']); g1=list(G.load_library()[('base','hand-1')]['gain'])
    tables=[('nominal',P0)]
    for nm in ['hand-1','hand-2','hand-4','hand-5']:
        ns=runpy.run_path(str(G.HERE/'policies'/f'365b-{nm.replace("hand-","hand")}.py')); POS=np.array(ns['_POSES'])
        for sub in [31,0,8,16,24,32,40,48,56]:
            tables.append((f'{nm}_s{sub}',POS[sub]))
    FG=[(0,4),(4,9),(9,13),(13,17),(17,22)]
    mean=P0.mean(axis=0)
    def tf(P,mode,e):
        if mode=='dev': return np.clip(mean+(P-mean)*(fac**e)[None,:],-2.2,2.2)
        if mode=='abs': return np.clip(P*(fac**e)[None,:],-2.2,2.2)
        if mode=='dev_f':
            fbar=np.array([fac[a:b].mean() for a,b in FG]); Q=P.copy()
            for fi,(a,b) in enumerate(FG): Q[:,a:b]=mean[a:b]+(P[:,a:b]-mean[a:b])*(fbar[fi]**e)
            return np.clip(Q,-2.2,2.2)
        if mode=='abs_f':
            fbar=np.array([fac[a:b].mean() for a,b in FG]); Q=P.copy()
            for fi,(a,b) in enumerate(FG): Q[:,a:b]=P[:,a:b]*(fbar[fi]**e)
            return np.clip(Q,-2.2,2.2)
    for mode in ['dev','abs','dev_f','abs_f']:
        for e in [-1.5,-1.0,-0.5,0.5,1.0,1.5]:
            tables.append((f'{mode}_{e}',tf(P0,mode,e)))
    for nm,path in [('ikp','/tmp/penopt/Pik_hand3.npy'),('ikt','/tmp/penopt/Pik_tip_hand3.npy')]:
        import os
        if os.path.exists(path):
            Q=np.load(path)
            for a in [0.15,0.3,0.5,0.7,0.85,1.0]:
                tables.append((f'{nm}_a{a}',np.clip(P0+a*(Q-P0),-2.2,2.2)))
    print('tables',len(tables),flush=True)
    cands=[]; labels=[]
    for tn,P in tables:
        for k in [0.94,0.97,1.0]:
            for hold in [6,10,12]:
                for gn,g in [('g3',g3),('g5',g5)]:
                    p=G.default_params(); p['table_override']=P.tolist(); p['scales']=[k]*8; p['gain']=list(g); p['hold']=hold; p['holds']=[hold]*8
                    cands.append(p); labels.append(f'{tn}_k{k}_h{hold}_{gn}')
    print('candidates',len(cands),flush=True)
    t0=time.time(); seeds8=[845232,845318,845235,845266,845245,845355,845286,845260]
    with G.EvalPool('base',hand,F[hand],workers=10) as pool:
        res=pool.eval(cands, seeds=[845232], chunk=2)
        ranked=sorted([(rows[0][2], rows[0][3] or 0, i) for i,rows in enumerate(res)], reverse=True)
        print('seed845232 top:', [(round(a,2),round(b,2),labels[i]) for a,b,i in ranked[:15]], f'({time.time()-t0:.1f}s)',flush=True)
        top=[i for _,_,i in ranked[:16]]
        pres=pool.eval([cands[i] for i in top], seeds=seeds8, chunk=2)
        pr=sorted([(G.rank_key(rows),i,rows) for i,rows in zip(top,pres)], key=lambda x:x[0], reverse=True)
        print('8-seed top:', [(int(k[0]),round(k[1],1),labels[i]) for k,i,_ in pr[:8]],flush=True)
        for k,i,rows in pr[:4]:
            print('  turns:', [round(r[2],2) for r in rows], labels[i], flush=True)
