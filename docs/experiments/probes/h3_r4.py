import sys, json, time, itertools, runpy
import numpy as np
sys.path.insert(0,'runtime')
import generate_hand_policies as G
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[float(f['factor']) for f in h['factors']] for h in rob['hands']}
    hand='hand-3'; raw0,P0=G._base_info('base'); P0=np.array(P0)
    ns=runpy.run_path(str(G.HERE/'policies'/'365b-hand5.py')); POS=np.array(ns['_POSES'])
    bases=[('nominal',P0),('hand5_s31',POS[31])]
    fg=[(0,4),(4,9),(9,13),(13,17),(17,22)]
    def remap(P,perm):
        Q=np.zeros_like(P)
        for tgt,src in enumerate(perm):
            a,b=fg[tgt]; c,d=fg[src]; nt=b-a; nsrc=d-c
            idx=[int(round(x)) for x in np.linspace(0,nsrc-1,nt)]
            Q[:,a:b]=P[:,[c+i for i in idx]]
        return Q
    cands=[]; labels=[]
    def add(P,label,hold,k=1.0):
        loop=np.array([np.clip(P[p]*k,-2.2,2.2) for p in range(8) for _ in range(hold)])
        p={'hold':6,'scales':[1.0]*8,'gain':[1.0]*5,'bucket_gain':[[1.0]*5 for _ in range(8)],
           'sub_gain':[[1.0]*5 for _ in range(64)],'sub_scale':[1.0]*64,'phase':[0]*64,
           'loop_override':loop.round(6).tolist()}
        cands.append(p); labels.append(f'{label}_h{hold}_k{k}')
    for bn,P in bases:
        for perm in itertools.permutations(range(5)):
            Q=remap(P,perm)
            for hold in [6,10]:
                add(Q,f'{bn}_perm{"".join(map(str,perm))}',hold)
    print('candidates',len(cands),flush=True)
    t0=time.time(); seeds=[845232,845318,845235,845266,845245,845355,845286,845260]
    with G.EvalPool('base',hand,F[hand],workers=10) as pool:
        res=pool.eval(cands, seeds=[845232], chunk=2)
        ranked=sorted([(rows[0][2], rows[0][3] or 0, i) for i,rows in enumerate(res)], reverse=True)
        print('seed845232 top:', [(round(a,2),round(b,2),labels[i]) for a,b,i in ranked[:12]], f'({time.time()-t0:.1f}s)',flush=True)
        top=[i for _,_,i in ranked[:12]]
        pres=pool.eval([cands[i] for i in top], seeds=seeds, chunk=2)
        pr=sorted([(G.rank_key(rows),i,rows) for i,rows in zip(top,pres)], key=lambda x:x[0], reverse=True)
        print('8-seed top:', [(int(k[0]),round(k[1],1),labels[i]) for k,i,_ in pr[:6]],flush=True)
