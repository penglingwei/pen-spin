import sys, time, json
import numpy as np
sys.path.insert(0,'/tmp/penopt')
import harness, search
if __name__ == '__main__':
    P=harness.orig_P(); C0=harness.init_C(P)
    kb=np.array([search.SCALES[b] for b in range(8)])
    base=C0*kb[:,None,None]
    fingers={'index':[0,1,2,3],'little':[4,5,6,7,8],'middle':[9,10,11,12],'ring':[13,14,15,16],'thumb':[17,18,19,20,21]}
    cands=[]; labels=[]
    for name,idx in fingers.items():
        for mult in [0.92,0.95,0.98,1.02,1.05,1.08]:
            C=base.copy(); C[:,:,idx]*=mult
            cands.append(C); labels.append(f'{name}_{mult}')
    cands.append(base); labels.append('base20')
    t=time.time()
    with harness.Pool('hand-1', workers=10) as pool:
        res=harness.eval_dynamic(pool, cands, seeds=harness.SEEDS, chunk=2)
    out=[]
    for i,lab in enumerate(labels):
        rows=res[i]; s=search.summarize(rows)
        out.append((s['passed'],s['score'],lab,s['turns'],s['maxHit']))
    out.sort(reverse=True)
    for p,sc,lab,tu,mh in out:
        print(f'{lab:16s} passed={p:3d} score={sc:7.1f} turns={tu:7.1f} maxHit={mh:4.1f}')
    print('elapsed %.1fs'%(time.time()-t))
