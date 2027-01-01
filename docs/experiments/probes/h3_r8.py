import sys, json, time, itertools
import numpy as np
sys.path.insert(0,'runtime')
import generate_hand_policies as G
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[float(f['factor']) for f in h['factors']] for h in rob['hands']}
    hand='hand-3'; raw0,P0=G._base_info('base'); P0=np.array(P0)
    old=json.load(open('data/hand-policies/base__hand-3.json'))['params']
    g3=list(old['gain'])
    FG=[(0,4),(4,9),(9,13),(13,17),(17,22)]
    cands=[]; labels=[]
    def add(off,label,k=0.94,hold=6):
        P=P0.copy()
        for fi,dv in enumerate(off):
            if dv!=0:
                a,b=FG[fi]; P[:,a:b]+=dv
        P=np.clip(P,-2.2,2.2)
        p=G.default_params(); p['table_override']=P.tolist(); p['scales']=[k]*8; p['gain']=g3; p['hold']=hold; p['holds']=[hold]*8
        cands.append(p); labels.append(f'{label}_k{k}_h{hold}')
    vals=[-1.2,-0.8,-0.4,-0.2,0.2,0.4,0.8,1.2]
    # 1-finger
    for fi in range(5):
        for v in vals:
            off=[0.0]*5; off[fi]=v
            for k in [0.94,1.0]: add(off,f'one{fi}_{v}',k)
    # middle x thumb
    for vm in vals:
        for vt in vals:
            off=[0.0]*5; off[2]=vm; off[4]=vt
            for k in [0.94,1.0]: add(off,f'm{vm}_t{vt}',k)
    # middle x thumb x index
    for vm in [-1.2,-0.8,-0.4,0.0,0.4,0.8,1.2]:
        for vt in [-1.2,-0.8,-0.4,0.0,0.4,0.8,1.2]:
            for vi in [-0.8,-0.4,0.0,0.4,0.8]:
                off=[vi,0.0,vm,0.0,vt]; add(off,f'i{vi}_m{vm}_t{vt}')
    # tuck middle to a fixed pose row
    for r in range(8):
        for vt in [-0.8,-0.4,0.0,0.4,0.8]:
            P=P0.copy(); P[:,FG[2][0]:FG[2][1]]=P0[r,FG[2][0]:FG[2][1]]; P[:,FG[4][0]:FG[4][1]]+=vt
            P=np.clip(P,-2.2,2.2)
            p=G.default_params(); p['table_override']=P.tolist(); p['scales']=[0.94]*8; p['gain']=g3; p['hold']=6; p['holds']=[6]*8
            cands.append(p); labels.append(f'tuckmid{r}_vt{vt}')
    print('candidates',len(cands),flush=True)
    t0=time.time(); seeds8=[845232,845318,845235,845266,845245,845355,845286,845260]
    with G.EvalPool('base',hand,F[hand],workers=10) as pool:
        res=pool.eval(cands, seeds=[845232], chunk=2)
        ranked=sorted([(rows[0][2], rows[0][3] or 0, i) for i,rows in enumerate(res)], reverse=True)
        print('seed845232 top:', [(round(a,2),round(b,2),labels[i]) for a,b,i in ranked[:15]], f'({time.time()-t0:.1f}s)',flush=True)
        top=[i for _,_,i in ranked[:14]]
        pres=pool.eval([cands[i] for i in top], seeds=seeds8, chunk=2)
        pr=sorted([(G.rank_key(rows),i,rows) for i,rows in zip(top,pres)], key=lambda x:x[0], reverse=True)
        print('8-seed top:', [(int(k[0]),round(k[1],1),labels[i]) for k,i,_ in pr[:6]],flush=True)
        for k,i,rows in pr[:3]:
            print('  turns:', [round(r[2],2) for r in rows], labels[i], flush=True)
