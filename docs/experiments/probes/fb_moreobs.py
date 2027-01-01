import sys, json, time, math
from pathlib import Path
import numpy as np
sys.path.insert(0,'runtime')
import generate_hand_policies as G
import feedback_lab as FB

A=list(range(845358,845486)); B=list(range(845486,845614)); C=list(range(845614,845742)); D=list(range(845742,845870)); E=list(range(845870,845998))
SEL=A[:32]+B[:32]+C[:32]
TEST=D[:32]+E[:32]
T=15
OFFS=[0,6,12,18,24,30,36,42]
BASE=15
CANDS=sorted(set(OFFS+[BASE]))
TICKS=[5,10,15]

def wobble(limit, rng):
    import mujoco
    q=np.empty(4); rot=np.empty(9)
    vec=rng.normal(size=3)
    mujoco.mju_axisAngle2Quat(q, vec/np.linalg.norm(vec), rng.uniform(-limit, limit))
    mujoco.mju_quat2Mat(rot, q)
    return rot.reshape(3,3)

def true_eye_components(true_eye):
    t=np.asarray(true_eye,dtype=float)
    pos=np.arctanh(np.clip(t[:3]*4.0,-0.999,0.999))/4.0
    return pos, t[3:]

def avg_eye(true_eye, N, rng):
    pos,d=true_eye_components(true_eye)
    ps=[]; ds=[]
    for _ in range(N):
        pos2=pos+rng.uniform(-0.008,0.008,3)+rng.uniform(-0.002,0.002,3)
        direction=wobble(0.015,rng) @ wobble(0.05,rng) @ d
        ps.append(pos2); ds.append(direction)
    p=np.mean(ps,axis=0); dv=np.mean(ds,axis=0); dv=dv/np.linalg.norm(dv)
    return np.concatenate([np.tanh(p*4)*0.25, dv])

def traj_feat(log):
    by={o['tick']:o for o in log}
    last=log[-1] if log else None
    out=[]
    for t in TICKS:
        o=by.get(t, last)
        if o is None:
            out += [0.0]*6
        else:
            out += [o['z'], o['tilt'], o['omega'], 1.0 if o['touched'] else 0.0,
                    math.cos(o['theta']), math.sin(o['theta'])]
    return np.array(out)

def features(mode, init, log, rng):
    eye=np.array(init['eye']); true_eye=np.array(init['true_eye']); traj=traj_feat(log)
    if mode=='eye': return eye
    if mode=='true_eye': return true_eye
    if mode=='avg4': return avg_eye(true_eye,4,rng)
    if mode=='avg16': return avg_eye(true_eye,16,rng)
    if mode=='traj': return traj
    if mode=='eye+traj': return np.concatenate([eye,traj])
    if mode=='true_eye+traj': return np.concatenate([true_eye,traj])
    raise ValueError(mode)

def knn_predict(Fsel, Ysel, Ftest, k, fallback_idx, tie_eps=1e-9):
    mu=Fsel.mean(axis=0); sd=Fsel.std(axis=0); sd[sd<1e-9]=1.0
    S=(Fsel-mu)/sd; Q=(Ftest-mu)/sd
    pred=[]
    for q in Q:
        d=np.linalg.norm(S-q,axis=1)
        idx=np.argsort(d)[:k]
        w=1.0/(d[idx]+1e-3)
        scores=(Ysel[:,idx]*w).sum(axis=1)
        best=int(np.argmax(scores))
        if scores[best] <= tie_eps:
            best=fallback_idx
        elif fallback_idx!=best and scores[best]-scores[fallback_idx] <= 0.15*abs(scores[best]):
            best=fallback_idx
        pred.append(best)
    return pred

def build_features(probe, mode, rng_seed=12345):
    out=[]; i=0
    for r in probe:
        out.append(features(mode, r[8]['init'], r[8]['log'], np.random.default_rng(rng_seed+i))); i+=1
    return np.array(out)

def eval_selector(mode, Fs, Ys, Ft, Yt, k, fallback_idx):
    sel_pred=knn_predict(Fs, Ys, Fs, k, fallback_idx)
    pred=knn_predict(Fs, Ys, Ft, k, fallback_idx)
    sp=int(sum(Ys[p,i] for i,p in enumerate(sel_pred)))
    tp=int(sum(Yt[p,i] for i,p in enumerate(pred)))
    return sp,tp,pred

if __name__=='__main__':
    rob=json.load(open('data/robustness.json')); F={h['id']:[float(f['factor']) for f in h['factors']] for h in rob['hands']}
    cfg,hid,srcdir='base','hand-4','generalized'
    p=G.params_from_script(Path('runtime/policies')/srcdir/G.script_name(cfg,hid)); p.pop('fine_phase',None)
    specs=[{'mode':'segmented','loops':[{'params':p}],'segments':[{'start':0,'loop':0,'rot':0},{'start':T,'loop':0,'rot':d}]} for d in CANDS]
    probe={'mode':'segmented','loops':[{'params':p}],'segments':[{'start':0,'loop':0,'rot':0}],'fb_period':5,'fb_delay':5,'log_states':True,'record_init':True}
    t0=time.time()
    with FB.FBPool(cfg,hid,F[hid],workers=10) as pool:
        sel_res=pool.eval(specs, seeds=SEL); test_res=pool.eval(specs, seeds=TEST)
        sel_probe=pool.eval([probe], seeds=SEL)[0]; test_probe=pool.eval([probe], seeds=TEST)[0]
    def mat(res, seeds):
        bys={s:i for i,s in enumerate(seeds)}
        M=np.zeros((len(CANDS),len(seeds)),dtype=int)
        for j,rows in enumerate(res):
            for r in rows: M[j,bys[r[0]]]=1 if r[1] else 0
        return M
    Ys=mat(sel_res,SEL); Yt=mat(test_res,TEST); base_idx=CANDS.index(BASE)
    print(f'=== {cfg}:{hid} SEL={len(SEL)} TEST={len(TEST)} T={T} CANDS={CANDS} [{time.time()-t0:.0f}s]', flush=True)
    print('  per-cand SEL', {c:int(Ys[j].sum()) for j,c in enumerate(CANDS)})
    print('  per-cand TEST', {c:int(Yt[j].sum()) for j,c in enumerate(CANDS)})
    print(f'  baseline SEL {int(Ys[base_idx].sum())}/{len(SEL)} TEST {int(Yt[base_idx].sum())}/{len(TEST)} | oracle SEL {int((Ys.sum(axis=0)>0).sum())}/{len(SEL)} TEST {int((Yt.sum(axis=0)>0).sum())}/{len(TEST)}', flush=True)
    np.savez('/tmp/penopt/fb_moreobs_hand4.npz', Ys=Ys, Yt=Yt, cands=np.array(CANDS))
    import pickle
    pickle.dump({'sel_probe':sel_probe,'test_probe':test_probe,'SEL':SEL,'TEST':TEST}, open('/tmp/penopt/fb_moreobs_probes.pkl','wb'))
    for mode in ['eye','true_eye','avg4','avg16','traj','eye+traj','true_eye+traj']:
        Fs=build_features(sel_probe, mode); Ft=build_features(test_probe, mode)
        line=[]; best=None
        for k in [1,3,5,9,15,25]:
            if k>len(SEL): continue
            sp,tp,pred=eval_selector(mode, Fs, Ys, Ft, Yt, k, base_idx)
            line.append(f'k{k}:sel {sp} test {tp}')
            if best is None or tp>best[0]: best=(tp,k,sp)
        print(f'  {mode:14s} best test={best[0]}/{len(TEST)} (k={best[1]}, sel={best[2]}/{len(SEL)}) | ' + '; '.join(line), flush=True)
    print('elapsed',round(time.time()-t0),'s', flush=True)
