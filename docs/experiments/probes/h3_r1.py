import sys, json, time, copy, runpy
import numpy as np
sys.path.insert(0,'runtime')
import generate_hand_policies as G
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[float(f['factor']) for f in h['factors']] for h in rob['hands']}
    hand='hand-3'; _i,buckets,subs=G.seed_groups(False)
    S0=[845232]
    raw0,P0=G._base_info('base'); P0=np.array(P0)
    # extract adapted tables
    tables=[('nominal',P0)]
    for nm in ['hand-1','hand-2','hand-4','hand-5']:
        path=G.HERE/'policies'/f'365b-{nm.replace("hand-","hand")}.py'
        if not path.exists(): continue
        try:
            ns=runpy.run_path(str(path))
            POS=np.array(ns['_POSES'])  # (64,8,22)
            # pick sub for seed 845232's eye if possible
            eye=None
            import simulate
            m,fr=simulate.load_scene(str(G.SCENE),False); d=simulate.mujoco.MjData(m)
            eye=simulate.drop(m,d,845232)
            b,sub,r=G._bucket_sub(eye)
            tables.append((f'{nm}_sub{sub}',POS[sub]))
            tables.append((f'{nm}_sub0',POS[0]))
        except Exception as e:
            print('extract fail',nm,e)
    for nm,path in [('ik_prev','/tmp/penopt/Pik_hand3.npy'),('ik_tip','/tmp/penopt/Pik_tip_hand3.npy')]:
        if __import__('os').path.exists(path): tables.append((nm,np.load(path)))
    print('tables:',[t[0] for t in tables],flush=True)
    orders={'id':[0,1,2,3,4,5,6,7],'rev':[7,6,5,4,3,2,1,0],'rot2':[2,3,4,5,6,7,0,1],'rot5':[5,6,7,0,1,2,3,4],'alt':[0,4,1,5,2,6,3,7]}
    cands=[]; labels=[]
    for tn,P in tables:
        for hold in [5,6,8,10,12,14,16,20]:
            for oname,perm in orders.items():
                for k in [0.96,1.0,1.04]:
                    loop=np.array([np.clip(P[perm[p]]*k,-2.2,2.2) for p in range(8) for _ in range(hold)])
                    p={'hold':6,'scales':[1.0]*8,'gain':[1.0]*5,
                       'bucket_gain':[[1.0]*5 for _ in range(8)],'sub_gain':[[1.0]*5 for _ in range(64)],
                       'sub_scale':[1.0]*64,'phase':[0]*64,'loop_override':loop.round(6).tolist()}
                    cands.append(p); labels.append(f'{tn}_h{hold}_{oname}_k{k}')
    # direct script loops for seed 845232
    import simulate
    m,fr=simulate.load_scene(str(G.SCENE),False); d=simulate.mujoco.MjData(m); eye=simulate.drop(m,d,845232)
    for nm in ['hand-1','hand-2','hand-4','hand-5']:
        path=G.HERE/'policies'/f'365b-{nm}.py'
        if not path.exists(): continue
        ns=runpy.run_path(str(path)); intro,loop=ns['play'](eye)
        loop=np.array(loop)
        for shift in range(0,len(loop),6):
            rot=np.roll(loop,-shift,axis=0)
            p={'hold':6,'scales':[1.0]*8,'gain':[1.0]*5,'bucket_gain':[[1.0]*5 for _ in range(8)],
               'sub_gain':[[1.0]*5 for _ in range(64)],'sub_scale':[1.0]*64,'phase':[0]*64,
               'loop_override':rot.round(6).tolist()}
            cands.append(p); labels.append(f'script_{nm}_shift{shift}')
    print('candidates',len(cands),flush=True)
    t0=time.time(); seed=845232
    with G.EvalPool('base',hand,F[hand],workers=10) as pool:
        res=pool.eval(cands, seeds=[seed], chunk=2)
        ranked=sorted([(rows[0][2], rows[0][3] or 0, i) for i,rows in enumerate(res)], reverse=True)
        print('seed845232 top:', [(round(a,2),round(b,2),labels[i]) for a,b,i in ranked[:15]], f'({time.time()-t0:.1f}s)',flush=True)
        top=[i for _,_,i in ranked[:12]]
        pres=pool.eval([cands[i] for i in top], seeds=[845232,845318,845235,845266,845245,845355,845286,845260], chunk=2)
        pr=sorted([(G.rank_key(rows),i,rows) for i,rows in zip(top,pres)], key=lambda x:x[0], reverse=True)
        print('8-seed top:', [(int(k[0]),round(k[1],1),labels[i]) for k,i,_ in pr[:8]],flush=True)
    json.dump({'labels':labels,'top':[(labels[i],round(float(rows[0][2]),3),rows[0][3]) for (_,_,i),rows in [] ]}, open('/tmp/penopt/h3_r1_done.json','w'))
