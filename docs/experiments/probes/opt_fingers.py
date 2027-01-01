import sys, json, time, itertools
import numpy as np
sys.path.insert(0,'/tmp/penopt')
import harness, search
FINGERS = {'index':[0,1,2,3],'little':[4,5,6,7,8],'middle':[9,10,11,12],'ring':[13,14,15,16],'thumb':[17,18,19,20,21]}

def build_C(scales, gains):
    P=harness.orig_P(); C0=harness.init_C(P)
    kb=np.array(scales)
    C=C0*kb[:,None,None]
    for fn,mult in gains.items():
        C[:,:,FINGERS[fn]]*=mult
    return C

def main():
    params=json.load(open('/tmp/penopt/params.json'))
    scales=params['scales']; gains=dict(params['gains'])
    sub=[s for i,s in enumerate(harness.SEEDS) if i%8 in (0,2,5)]
    cands=[]; labels=[]
    def add(g,lab):
        cands.append(build_C(scales,g)); labels.append(lab)
    add(gains,'current')
    for v in [1.03,1.04,1.06,1.07]:
        g=dict(gains); g['ring']=v; add(g,f'ring{v}')
    for v in [1.03,1.04,1.06,1.07]:
        g=dict(gains); g['thumb']=v; add(g,f'thumb{v}')
    for v in [1.0,1.01,1.03,1.04]:
        g=dict(gains); g['middle']=v; add(g,f'middle{v}')
    for v in [0.94,0.96,0.97,0.98,1.02]:
        g=dict(gains); g['index']=v; add(g,f'index{v}')
    for v in [0.96,0.98,1.02]:
        g=dict(gains); g['little']=v; add(g,f'little{v}')
    # combos
    for lab,mods in [('idx97+lit98',{'index':0.97,'little':0.98}),('idx97+mid103',{'index':0.97,'middle':1.03}),('mid103+thumb104',{'middle':1.03,'thumb':1.04}),('ring106+mid103',{'ring':1.06,'middle':1.03}),('idx97+mid103+lit98',{'index':0.97,'middle':1.03,'little':0.98}),('ring106+thumb104+mid103',{'ring':1.06,'thumb':1.04,'middle':1.03})]:
        g=dict(gains); g.update(mods); add(g,lab)
    print('candidates',len(cands),'subset',len(sub),flush=True)
    t=time.time()
    with harness.Pool('hand-1', workers=10) as pool:
        res=harness.eval_dynamic(pool, cands, seeds=sub, chunk=2)
    out=[]
    for i,lab in enumerate(labels):
        rows=res[i]; s=search.summarize(rows)
        out.append((s['passed'],s['score'],lab,s['turns'],s['maxHit'],i))
    out.sort(reverse=True)
    for p,sc,lab,tu,mh,i in out:
        print(f'{lab:28s} passed={p:2d}/{len(sub)} score={sc:7.1f} turns={tu:6.1f} maxHit={mh:4.1f}', flush=True)
    print('elapsed %.1fs'%(time.time()-t),flush=True)
    json.dump({'labels':labels,'out':out}, open('/tmp/penopt/fingers_out.json','w'))

if __name__=='__main__':
    main()
