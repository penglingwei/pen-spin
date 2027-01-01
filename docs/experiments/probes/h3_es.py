import sys, json, time, random, copy
import numpy as np
sys.path.insert(0,'runtime')
import generate_hand_policies as G

def build_loop(P, hold, order=None):
    perm=list(range(8)) if order is None else order
    return np.array([np.clip(P[perm[p]],-2.2,2.2) for p in range(8) for _ in range(hold)])

def mk(loop):
    return {'hold':6,'scales':[1.0]*8,'gain':[1.0]*5,'bucket_gain':[[1.0]*5 for _ in range(8)],
            'sub_gain':[[1.0]*5 for _ in range(64)],'sub_scale':[1.0]*64,'phase':[0]*64,
            'loop_override':np.asarray(loop).round(6).tolist()}

def fit(rows):
    passes=sum(1 for r in rows if r[1]); turns=sum(min(r[2],10.0) for r in rows)
    hit=sum(min(r[3] or 0.0,60.0) for r in rows)/60.0
    mx=max((r[2] for r in rows), default=0.0)
    return (passes, round(turns,3), round(mx,3), round(hit*0.1,3))

if __name__=='__main__':
    mode=sys.argv[1] if len(sys.argv)>1 else 'affine'
    gens=int(sys.argv[2]) if len(sys.argv)>2 else 10
    pop=int(sys.argv[3]) if len(sys.argv)>3 else 64
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[float(f['factor']) for f in h['factors']] for h in rob['hands']}
    hand='hand-3'; raw0,P0=G._base_info('base'); P0=np.array(P0)
    rng=np.random.default_rng(20261231)
    seeds=[845232]
    t0=time.time()
    if mode=='affine':
        mean=P0.mean(axis=0); dim=44
        theta=np.concatenate([np.ones(22), np.zeros(22)])
        sigma=np.concatenate([np.full(22,0.18), np.full(22,0.12)])
        def make(t,hold=6):
            a=t[:22]; b=t[22:]
            P=np.clip(mean+a[None,:]*(P0-mean)+b[None,:],-2.2,2.2)
            return make_loop(P,hold)
    elif mode=='poses':
        dim=176; theta=P0.reshape(-1).copy(); sigma=np.full(176,0.10)
        def make(t,hold=6):
            P=np.clip(t.reshape(8,22),-2.2,2.2); return make_loop(P,hold)
    elif mode=='gait':
        # base 22 + amp 5 + phase 5 + freq 1 + second harmonic amp 5 + 2nd phase 5 = 43
        dim=43
        theta=np.zeros(dim); theta[22:27]=0.4; theta[27:32]=np.arange(5)*1.2; theta[37]=1.0; theta[32]=2.0
        sigma=np.concatenate([np.full(22,0.15),np.full(10,0.2),[0.3],np.full(10,0.2)])
        FG=[(0,4),(4,9),(9,13),(13,17),(17,22)]
        T=np.arange(48)
        def make(t,hold=6):
            base=t[:22]; amp=t[22:27]; ph=t[27:32]; f=max(0.5,abs(t[32])); amp2=t[33:38]; ph2=t[38:43]
            loop=np.tile(base,(48,1)).astype(float)
            for fi,(a,b) in enumerate(FG):
                wave=amp[fi]*np.sin(2*np.pi*f*T/48+ph[fi])+amp2[fi]*np.sin(4*np.pi*f*T/48+ph2[fi])
                loop[:,a:b]+=wave[:,None]
            return np.clip(loop,-2.2,2.2)
    if mode=='poses2':
        c=json.load(open(G.ROOT/'data'/'hand-policies'/'base__hand-3.json')); oldp=c['params']
        base_gain=list(oldp['gain']); base_k=float(oldp['scales'][0])
        dim=176; theta=P0.reshape(-1).copy(); sigma=np.full(176,0.07)
        k=base_k
        def make_loop(P,hold=6): return build_loop(P,hold)
        def make(t,hold=6):
            P=np.clip(t.reshape(8,22),-2.2,2.2)
            loop=build_loop(P,hold)
            p=G.default_params(); p['scales']=[base_k]*8; p['gain']=base_gain; p['table_override']=P.tolist(); p['hold']=hold; p['holds']=[hold]*8
            return p
    else:
        def make_loop(P,hold=6):
            return build_loop(P,hold)
    # init population around theta
    def sample(scale=1.0):
        return theta + rng.normal(0,sigma*scale,size=dim)
    def clamp(t): return np.clip(t,-3.0,3.0)
    holds=[6]
    with G.EvalPool('base',hand,F[hand],workers=10) as pool:
        best=None
        for gen in range(gens):
            cands=[]; ts=[]
            hold_choices=[6,8,10] if gen>=3 else [6]
            for k in range(pop):
                if k==0:
                    t=theta.copy(); hold=holds[0]
                else:
                    sc=1.0 if gen<4 else (0.7 if gen<7 else 0.45)
                    t=clamp(theta+rng.normal(0,sigma*sc,size=dim))
                    hold=int(rng.choice(hold_choices))
                if mode=='poses2':
                    cands.append(make(t,hold)); ts.append((t,hold))
                else:
                    try: loop=make(t,hold)
                    except Exception: loop=make(theta,6)
                    cands.append(mk(loop)); ts.append((t,hold))
            res=pool.eval(cands, seeds=seeds, chunk=2)
            scored=sorted([(fit(rows),i,rows) for i,rows in enumerate(res)], reverse=True)
            top=scored[:6]
            if best is None or scored[0][0]>best[0]:
                best=(scored[0][0], copy.deepcopy(ts[scored[0][1]][0]), ts[scored[0][1]][1], scored[0][2], copy.deepcopy(cands[scored[0][1]]))
                json.dump({'mode':mode,'theta':best[1].tolist(),'hold':best[2],'fit':best[0]}, open(f'/tmp/penopt/h3_es_{mode}_best.json','w'))
            # update mean: weighted average of top 6
            ws=np.array([1.0,0.8,0.6,0.5,0.4,0.3])[:len(top)]; ws/=ws.sum()
            newtheta=sum(w*ts[i][0] for w,(_,i,_) in zip(ws,top))
            holds[0]=ts[top[0][1]][1]
            theta=clamp(0.5*theta+0.5*newtheta)
            print(f'gen{gen}: best={scored[0][0]} turns={[round(r[2],2) for r in scored[0][2]]} hit={[round(r[3] or 0,2) for r in scored[0][2]]} hold={ts[scored[0][1]][1]} top3={[int(s[0][1]) for s in top[:3]]} ({time.time()-t0:.1f}s)',flush=True)
            if scored[0][0][0]>0:
                # evaluate best on 8 seeds + full
                print('PASS FOUND, evaluating probe/full...',flush=True)
                p_best=best[4]
                probe=G.strat_subset(G.seed_groups(False)[1],3)
                pr=pool.eval([p_best], seeds=probe)[0]; print('probe24:',G.summarize(pr),flush=True)
                fr=pool.eval([p_best], seeds=G.SEEDS)[0]; print('full:',G.summarize(fr),flush=True)
                break
        print('DONE best:',best[0],'theta saved; elapsed',round(time.time()-t0,1),flush=True)
