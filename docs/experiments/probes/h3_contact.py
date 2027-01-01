import sys, json, math
import numpy as np, mujoco
sys.path.insert(0,'runtime')
import generate_hand_policies as G
import simulate
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[float(f['factor']) for f in h['factors']] for h in rob['hands']}
    raw,P=G._base_info('base'); P=np.array(P)
    loop=np.concatenate([[P[k]]*6 for k in range(8)])
    for label,hand in [('nominal',None),('hand-3','hand-3')]:
        m,fr=simulate.load_scene(str(G.SCENE),False)
        if hand:
            simulate.apply_hand_factors(m,F[hand])
        d=mujoco.MjData(m)
        eye=simulate.drop(m,d,845232)
        (pen,)=np.flatnonzero(m.geom_bodyid==m.nbody-1)
        pen_bodies=set(np.flatnonzero(m.geom_bodyid==m.nbody-1).tolist())
        counts={}; touches=[]; pen_xy=[]
        for tick in range(1200):
            d.ctrl[::2]=loop[tick%len(loop)]
            for _ in range(8):
                mujoco.mj_step(m,d)
                c=d.contact
                if len(c.geom):
                    for g1,g2,dist in zip(c.geom1,c.geom2,c.dist):
                        if (g1==pen or g2==pen) and dist<=0:
                            other=g2 if g1==pen else g1
                            b=m.geom_bodyid[other]
                            counts[int(b)]=counts.get(int(b),0)+1
            if not touches and d.contact.geom.size and ((d.contact.geom==pen).any(axis=1) & (m.geom_bodyid[d.contact.geom]!=0).all(axis=1) & (d.contact.dist<=0)).any():
                touches.append((tick*0.005, d.qpos[24:26].round(3).tolist()))
            pen_xy.append(d.qpos[24:26].copy())
        pen_xy=np.array(pen_xy)
        print(label,'eye',np.round(eye,4),'first_touch',touches[:1],'pen_xy range',pen_xy.min(axis=0).round(3),pen_xy.max(axis=0).round(3))
        print(label,'pen z min/max/end',round(d.qpos[26],3), 'contacts:',sorted([(m.body(b).name,c) for b,c in counts.items()], key=lambda x:-x[1])[:12])
