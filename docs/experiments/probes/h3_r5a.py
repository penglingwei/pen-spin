import sys, json, time
import numpy as np
sys.path.insert(0,'runtime')
import generate_hand_policies as G
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[float(f['factor']) for f in h['factors']] for h in rob['hands']}
    hand='hand-3'; raw0,P0=G._base_info('base'); P0=np.array(P0)
    base=np.array([P0[p] for p in range(8) for _ in range(6)])
    cands=[]; labels=[]
    def mk(loop):
        return {'hold':6,'scales':[1.0]*8,'gain':[1.0]*5,'bucket_gain':[[1.0]*5 for _ in range(8)],
                'sub_gain':[[1.0]*5 for _ in range(64)],'sub_scale':[1.0]*64,'phase':[0]*64,
                'loop_override':np.asarray(loop).round(6).tolist()}
    for s in range(48):
        cands.append(mk(np.roll(base,-s,axis=0))); labels.append(f'shift{s}')
    # speed: resample 48 ticks to L ticks
    idx=np.arange(48)
    for L in [12,16,24,32,36,40,56,64,72,80,96,120]:
        src=np.linspace(0,47,L)
        loop=np.array([np.interp(src,idx,base[:,j]) for j in range(22)]).T
        cands.append(mk(loop)); labels.append(f'len{L}')
    # intro of length I from various poses before base loop (rolled 0 and best shifts later)
    for I in [3,6,12,24,36]:
        for srcname,pose in [('p0',P0[0]),('mean',P0.mean(axis=0)),('p4',P0[4])]:
            loop=np.vstack([np.tile(pose,(I,1)), base])
            cands.append(mk(loop)); labels.append(f'intro{I}_{srcname}')
    print('candidates',len(cands),flush=True)
    t0=time.time(); seeds=[845232,845318,845235,845266,845245,845355,845286,845260]
    with G.EvalPool('base',hand,F[hand],workers=10) as pool:
        res=pool.eval(cands, seeds=[845232], chunk=2)
        ranked=sorted([(rows[0][2], rows[0][3] or 0, i) for i,rows in enumerate(res)], reverse=True)
        print('seed845232 top:', [(round(a,2),round(b,2),labels[i]) for a,b,i in ranked[:12]], f'({time.time()-t0:.1f}s)',flush=True)
        top=[i for _,_,i in ranked[:10]]
        pres=pool.eval([cands[i] for i in top], seeds=seeds, chunk=2)
        pr=sorted([(G.rank_key(rows),i,rows) for i,rows in zip(top,pres)], key=lambda x:x[0], reverse=True)
        print('8-seed top:', [(int(k[0]),round(k[1],1),labels[i]) for k,i,_ in pr[:5]],flush=True)
