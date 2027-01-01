import sys, json, time, copy
import numpy as np, mujoco
sys.path.insert(0,'runtime')
import generate_hand_policies as G

FG=[[0,1,2,3],[4,5,6,7,8],[9,10,11,12],[13,14,15,16],[17,18,19,20,21]]
TIP=[5,10,14,18,23]; PREV=[4,9,13,17,22]  # body ids for last two bodies of each finger

def fk_model(hand, thick=False):
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[float(f['factor']) for f in h['factors']] for h in rob['hands']}
    m,fr=G.simulate.load_scene(str(G.SCENE),thick)
    G.simulate.apply_hand_factors(m,F[hand])
    d=mujoco.MjData(m)
    return m,d

def fk(m,d,angles):
    d.qpos[:22]=angles
    mujoco.mj_forward(m,d)
    return d.xpos

def encode(P):
    return ''.join(chr((round(float(P[p][j])/0.014)+101)%226) for j in range(22) for p in range(8))

def ik_table(P, hand, use_prev=True, iters=25):
    m,d=fk_model(hand)
    # nominal model for targets
    mn,dn=G.simulate.load_scene(str(G.SCENE),False); dn=mujoco.MjData(mn)
    out=np.array(P,dtype=float)
    lam=1e-3; eps=1e-5
    for p in range(8):
        for fi,js in enumerate(FG):
            q0=np.array(P[p][js],dtype=float)
            d.qpos[:22]=P[p]; mujoco.mj_forward(mn,dn)
            tgt=[dn.xpos[TIP[fi]].copy()]+([dn.xpos[PREV[fi]].copy()] if use_prev else [])
            tgt=np.concatenate(tgt)
            q=q0.copy()
            def f(qv):
                a=P[p].copy(); a[js]=qv; d.qpos[:22]=a; mujoco.mj_forward(m,d)
                return np.concatenate([d.xpos[TIP[fi]]]+([d.xpos[PREV[fi]]] if use_prev else []))
            for it in range(iters):
                cur=f(q); err=tgt-cur
                if np.linalg.norm(err)<2e-4: break
                J=np.zeros((len(tgt),len(js)))
                for k in range(len(js)):
                    qp=q.copy(); qp[k]+=eps; J[:,k]=(f(qp)-cur)/eps
                dq=J.T@np.linalg.solve(J@J.T+lam*np.eye(len(tgt)),err)
                q=q+dq
                # simple clamp to +-2.2 rad
                q=np.clip(q,-2.2,2.2)
            out[p][js]=q
    return out

if __name__=='__main__':
    raw0,P0=G._base_info('base'); P0=np.array(P0)
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[float(f['factor']) for f in h['factors']] for h in rob['hands']}
    lib=G.load_library()
    hand='hand-3'; _i,buckets,subs=G.seed_groups(False); probe=G.strat_subset(buckets,3)
    t0=time.time()
    Pik=ik_table(P0,hand,use_prev=True)
    Pik_tip=ik_table(P0,hand,use_prev=False)
    np.save('/tmp/penopt/Pik_hand3.npy',Pik); np.save('/tmp/penopt/Pik_tip_hand3.npy',Pik_tip)
    print('IK done %.1fs; max change %.3f rad'%(time.time()-t0, float(np.max(np.abs(Pik-P0)))), flush=True)
    tables=[('ik_prev',Pik),('ik_tip',Pik_tip),('orig',P0)]
    gs=[('id',[1.0]*5)]+[(nm,lib[('base',nm)]['gain']) for nm in ['hand-2','hand-5','hand-1'] if ('base',nm) in lib]
    res_all=[]
    for tname,P in tables:
        raw=encode(P); text="for c in'"+raw+"'[int"
        cands=[]; labels=[]
        for k in [0.90,0.94,0.97,1.00,1.03,1.06,1.10]:
            for hold in [6,10,12,14,16]:
                for gn,g in gs:
                    p=G.default_params(); p['hold']=hold; p['holds']=[hold]*8; p['scales']=[k]*8; p['gain']=list(g)
                    cands.append(p); labels.append(f'{tname}_h{hold}_k{k}_{gn}')
        with G.EvalPool('base',hand,F[hand],workers=10,table_text=text) as pool:
            res=pool.eval(cands, seeds=probe, chunk=2)
            ranked=sorted([(G.rank_key(rows),i,rows) for i,rows in enumerate(res)], reverse=True)
            print(f'{tname} probe_top:', [(int(k[0]),round(k[1],1),labels[i]) for k,i,_ in ranked[:6]], f'({time.time()-t0:.1f}s)', flush=True)
            top=[i for _,i,_ in ranked[:6]]
            full=pool.eval([cands[i] for i in top], seeds=G.SEEDS)
        for i,rows in zip(top,full):
            s=G.summarize(rows); print('  full',labels[i],s,flush=True)
            if s['passed']>0:
                json.dump({'table':encode(P),'params':cands[i],'label':labels[i]}, open(f'/tmp/penopt/ik_pass_{labels[i]}.json','w'))
                res_all.append((s['passed'],labels[i]))
    print('IK probe done %.1fs; passes:'%(time.time()-t0), res_all, flush=True)
