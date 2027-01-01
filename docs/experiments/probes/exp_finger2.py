import sys, time, json
import numpy as np
sys.path.insert(0,'/tmp/penopt')
import harness, search
if __name__ == '__main__':
    P=harness.orig_P(); C0=harness.init_C(P)
    kb=np.array([search.SCALES[b] for b in range(8)])
    base=C0*kb[:,None,None]
    F={'index':[0,1,2,3],'little':[4,5,6,7,8],'middle':[9,10,11,12],'ring':[13,14,15,16],'thumb':[17,18,19,20,21]}
    combos=[
      {'ring':1.05,'thumb':1.05},
      {'ring':1.05,'thumb':1.04},
      {'ring':1.05,'thumb':1.06},
      {'ring':1.05,'middle':0.98},
      {'ring':1.05,'index':0.97},
      {'ring':1.05,'little':1.02},
      {'ring':1.05,'little':0.98},
      {'ring':1.06,'thumb':1.05},
      {'ring':1.04,'thumb':1.05},
      {'ring':1.05,'thumb':1.05,'middle':0.98},
      {'ring':1.05,'thumb':1.05,'index':0.97},
      {'ring':1.05,'thumb':1.05,'little':0.98},
      {'ring':1.06,'thumb':1.06,'middle':0.98},
      {'ring':1.05,'thumb':1.05,'middle':1.02},
      {'ring':1.05,'thumb':1.05,'index':1.02},
    ]
    cands=[]; labels=[]
    for combo in combos:
        C=base.copy()
        for fn,mult in combo.items(): C[:,:,F[fn]]*=mult
        cands.append(C); labels.append('+'.join(f'{k}{v}' for k,v in combo.items()))
    t=time.time()
    with harness.Pool('hand-1', workers=10) as pool:
        res=harness.eval_dynamic(pool, cands, seeds=harness.SEEDS, chunk=2)
    out=[]
    for i,lab in enumerate(labels):
        rows=res[i]; s=search.summarize(rows)
        out.append((s['passed'],s['score'],lab,s['turns'],s['maxHit']))
    out.sort(reverse=True)
    for p,sc,lab,tu,mh in out:
        print(f'{lab:42s} passed={p:3d} score={sc:7.1f} turns={tu:7.1f} maxHit={mh:4.1f}', flush=True)
    print('elapsed %.1fs'%(time.time()-t), flush=True)
