import sys, json, time, runpy, math
import numpy as np
sys.path.insert(0,'runtime')
import generate_hand_policies as G
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[float(f['factor']) for f in h['factors']] for h in rob['hands']}
    fac=np.array(F['hand-3']); hand='hand-3'
    raw0,P0=G._base_info('base'); P0=np.array(P0)
    # base tables: nominal, hand-5 sub31, hand-1 sub31
    bases=[('nominal',P0)]
    for nm in ['hand-1','hand-5','hand-2']:
        path=G.HERE/'policies'/f'365b-{nm}.py'
        if path.exists():
            ns=runpy.run_path(str(path)); POS=np.array(ns['_POSES'])
            bases.append((f'{nm}_s31',POS[31])); bases.append((f'{nm}_mean',POS.mean(axis=0)))
    FG=[(0,4),(4,9),(9,13),(13,17),(17,22)]
    cands=[]; labels=[]
    def add(P,label,hold,order,k):
        perm={'id':[0,1,2,3,4,5,6,7],'rot2':[2,3,4,5,6,7,0,1],'rev':[7,6,5,4,3,2,1,0]}[order]
        loop=np.array([np.clip(P[perm[p]]*k,-2.2,2.2) for p in range(8) for _ in range(hold)])
        p={'hold':6,'scales':[1.0]*8,'gain':[1.0]*5,'bucket_gain':[[1.0]*5 for _ in range(8)],
           'sub_gain':[[1.0]*5 for _ in range(64)],'sub_scale':[1.0]*64,'phase':[0]*64,
           'loop_override':loop.round(6).tolist()}
        cands.append(p); labels.append(f'{label}_h{hold}_{order}_k{k}')
    def transform(P, base_mean, mode, exp):
        Q=P.copy()
        if mode=='dev':
            Q=base_mean+ (P-base_mean)*(fac**exp)[None,:]
        elif mode=='abs':
            Q=P*(fac**exp)[None,:]
        elif mode=='dev_finger':
            fbar=np.array([fac[a:b].mean() for a,b in FG])
            for fi,(a,b) in enumerate(FG):
                Q[:,a:b]=base_mean[a:b]+(P[:,a:b]-base_mean[a:b])*(fbar[fi]**exp)
        elif mode=='abs_finger':
            fbar=np.array([fac[a:b].mean() for a,b in FG])
            for fi,(a,b) in enumerate(FG):
                Q[:,a:b]=P[:,a:b]*(fbar[fi]**exp)
        return np.clip(Q,-2.2,2.2)
    for bn,P in bases:
        mean=P.mean(axis=0)
        transforms=[('orig',P)]
        for mode,exps in [('dev',[-1.0,-0.5,0.5,1.0,1.5]),('abs',[-1.0,-0.5,0.5,1.0]),('dev_finger',[0.5,1.0,1.5]),('abs_finger',[-1.0,0.5,1.0])]:
            for e in exps:
                transforms.append((f'{mode}_{e}', transform(P,mean,mode,e)))
        for tn,Q in transforms:
            for hold in [6,10,14]:
                for order in ['id','rot2','rev']:
                    for k in [0.97,1.0,1.03]:
                        add(Q,f'{bn}_{tn}',hold,order,k)
    print('candidates',len(cands),flush=True)
    t0=time.time(); seeds=[845232,845318,845235,845266,845245,845355,845286,845260]
    with G.EvalPool('base',hand,F[hand],workers=10) as pool:
        res=pool.eval(cands, seeds=[845232], chunk=2)
        ranked=sorted([(rows[0][2], rows[0][3] or 0, i) for i,rows in enumerate(res)], reverse=True)
        print('seed845232 top:', [(round(a,2),round(b,2),labels[i]) for a,b,i in ranked[:15]], f'({time.time()-t0:.1f}s)',flush=True)
        top=[i for _,_,i in ranked[:20]]
        pres=pool.eval([cands[i] for i in top], seeds=seeds, chunk=2)
        pr=sorted([(G.rank_key(rows),i,rows) for i,rows in zip(top,pres)], key=lambda x:x[0], reverse=True)
        print('8-seed top:', [(int(k[0]),round(k[1],1),labels[i]) for k,i,_ in pr[:10]],flush=True)
        for k,i,rows in pr[:5]:
            print('  top8 rows turns:', [round(r[2],2) for r in rows], labels[i], flush=True)
