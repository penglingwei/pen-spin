import sys, json, time, itertools
from pathlib import Path
import numpy as np
sys.path.insert(0,'runtime')
import generate_hand_policies as G
import feedback_lab as FB
A=list(range(845358,845486)); B=list(range(845486,845614)); C=list(range(845614,845742)); D=list(range(845742,845870)); E=list(range(845870,845998))
SEL=A[:8]+B[:8]+C[:8]; TEST=D[:12]+E[:12]
T=15  # 0.3 s feedback point
OFFS=[0,6,12,18,24,30,36,42]
if __name__=='__main__':
    rob=json.load(open('data/robustness.json')); F={h['id']:[float(f['factor']) for f in h['factors']] for h in rob['hands']}
    for cfg,hid,srcdir in [('base','hand-4','generalized'),('base','hand-5','meta-generalized')]:
        p=G.params_from_script(Path('runtime/policies')/srcdir/G.script_name(cfg,hid)); p.pop('fine_phase',None)
        # continuous candidate = T % L
        base_spec={'mode':'segmented','loops':[{'params':p}],'segments':[{'start':0,'loop':0,'rot':0}]}
        # compute L via a quick probe? loop length from params hold
        hold=int(p.get('hold',6)); L=8*hold
        cands=sorted(set(OFFS+[T % L]))
        specs=[]
        for d in cands:
            specs.append({'mode':'segmented','loops':[{'params':p}],'segments':[{'start':0,'loop':0,'rot':0},{'start':T,'loop':0,'rot':d}]})
        probe={'mode':'segmented','loops':[{'params':p}],'segments':[{'start':0,'loop':0,'rot':0}],'fb_period':5,'fb_delay':5,'log_states':True}
        t0=time.time()
        with FB.FBPool(cfg,hid,F[hid],workers=10) as pool:
            sel_res=pool.eval(specs, seeds=SEL)
            test_res=pool.eval(specs, seeds=TEST)
            sel_probe=pool.eval([probe], seeds=SEL)[0]
            test_probe=pool.eval([probe], seeds=TEST)[0]
        def mat(res, seeds):
            bys={s:i for i,s in enumerate(seeds)}
            M=np.zeros((len(cands),len(seeds)),dtype=int)
            for j,d in enumerate(cands):
                for r in res[j]:
                    M[j,bys[r[0]]]=1 if r[1] else 0
            return M
        Ms=mat(sel_res,SEL); Mt=mat(test_res,TEST)
        def feats(probe_rows, seeds):
            bys={s:i for i,s in enumerate(seeds)}; Fm=np.zeros((len(seeds),5))
            for r in probe_rows:
                i=bys[r[0]]; log=r[8] if len(r)>8 else []
                o=next((x for x in log if x['tick']==T), log[-1] if log else None)
                Fm[i]=[o['z'],o['tilt'],o['omega'],o['touched'],o['theta']] if o else 0
            return Fm
        Fs=feats(sel_probe,SEL); Ft=feats(test_probe,TEST)
        print(f'=== {cfg}:{hid} hold={hold} L={L} T={T} cands={cands} sel_n={len(SEL)} test_n={len(TEST)}')
        print('  per-cand sel', dict(zip(cands,[int(Ms[j].sum()) for j in range(len(cands))])))
        print('  per-cand test', dict(zip(cands,[int(Mt[j].sum()) for j in range(len(cands))])))
        base_idx=cands.index(T%L)
        print(f'  baseline(continuous) sel {int(Ms[base_idx].sum())} test {int(Mt[base_idx].sum())}; oracle union sel {int((Ms.sum(axis=0)>0).sum())} test {int((Mt.sum(axis=0)>0).sum())}', flush=True)
        # simple rule search on selection: thresholds on one feature choose between two offsets (including baseline)
        best_rules=[]
        feat_names=['z','tilt','omega','touched','theta']
        for fi in range(4):
            vals=sorted(set(Fs[:,fi]))
            for th in vals:
                for a in range(len(cands)):
                    for b in range(len(cands)):
                        if a==b: continue
                        pred=np.where(Fs[:,fi]>th,b,a)
                        score=int(Ms[pred,np.arange(len(SEL))].sum())
                        best_rules.append((score,fi,th,a,b))
        best_rules.sort(reverse=True)
        # dedup by (fi,a,b)
        seen=set(); tops=[]
        for sc,fi,th,a,b in best_rules:
            if (fi,a,b) in seen: continue
            seen.add((fi,a,b)); tops.append((sc,fi,th,a,b))
            if len(tops)>=5: break
        print('  top stumps (sel_score, feat, th, low_off, high_off):', [(sc,feat_names[fi],round(th,3),cands[a],cands[b]) for sc,fi,th,a,b in tops])
        for sc,fi,th,a,b in tops[:2]:
            predt=np.where(Ft[:,fi]>th,b,a)
            print(f'    test rule {feat_names[fi]}>{th:.3f}?{cands[b]}:{cands[a]} -> {int(Mt[predt,np.arange(len(TEST))].sum())}/{len(TEST)}')
        print('  elapsed',round(time.time()-t0),'s', flush=True)
