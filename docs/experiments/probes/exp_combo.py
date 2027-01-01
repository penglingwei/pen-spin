import sys, time, json
import numpy as np
sys.path.insert(0,'/tmp/penopt')
import harness, search
F={'index':[0,1,2,3],'little':[4,5,6,7,8],'middle':[9,10,11,12],'ring':[13,14,15,16],'thumb':[17,18,19,20,21]}
def build_C(scales, gains):
    P=harness.orig_P(); C0=harness.init_C(P)
    C=C0*np.array(scales)[:,None,None]
    for fn,mult in gains.items(): C[:,:,F[fn]]*=mult
    return C
if __name__=='__main__':
    scales=json.load(open('/tmp/penopt/params.json'))['scales']
    base={'index':1.0,'little':1.0,'middle':1.03,'ring':1.05,'thumb':1.05}
    combos=[
      ('r105_t105_m103', {'ring':1.05,'thumb':1.05,'middle':1.03}),
      ('r106_t105_m102', {'ring':1.06,'thumb':1.05,'middle':1.02}),
      ('r106_t105_m103', {'ring':1.06,'thumb':1.05,'middle':1.03}),
      ('r105_t107_m102', {'ring':1.05,'thumb':1.07,'middle':1.02}),
      ('r105_t106_m103', {'ring':1.05,'thumb':1.06,'middle':1.03}),
      ('r106_t106_m103', {'ring':1.06,'thumb':1.06,'middle':1.03}),
      ('r106_t107_m103', {'ring':1.06,'thumb':1.07,'middle':1.03}),
      ('r105_t105_m103_idx98', {'ring':1.05,'thumb':1.05,'middle':1.03,'index':0.98}),
      ('r106_t105_m103_lit98', {'ring':1.06,'thumb':1.05,'middle':1.03,'little':0.98}),
      ('r106_t105_m103_idx97', {'ring':1.06,'thumb':1.05,'middle':1.03,'index':0.97}),
      ('r107_t105_m103', {'ring':1.07,'thumb':1.05,'middle':1.03}),
      ('r106_t104_m103', {'ring':1.06,'thumb':1.04,'middle':1.03}),
    ]
    cands=[]; labels=[]
    for lab,g in combos:
        gg=dict(base); gg.update(g)
        cands.append(build_C(scales,gg)); labels.append(lab)
    t=time.time()
    with harness.Pool('hand-1', workers=10) as pool:
        res=harness.eval_dynamic(pool, cands, seeds=harness.SEEDS, chunk=2)
    out=[]
    for i,lab in enumerate(labels):
        rows=res[i]; s=search.summarize(rows)
        out.append((s['passed'],s['score'],lab,s['turns'],s['maxHit'],i))
    out.sort(reverse=True)
    for p,sc,lab,tu,mh,i in out:
        print(f'{lab:26s} passed={p:3d}/128 score={sc:7.1f} turns={tu:7.1f} maxHit={mh:4.1f}', flush=True)
        json.dump(rows_to_dict if False else [], open('/dev/null','w')) if False else None
    print('elapsed %.1fs'%(time.time()-t), flush=True)
    # save top rows
    best=out[0]
    json.dump({'labels':labels,'out':[(p,sc,lab,tu,mh,i) for p,sc,lab,tu,mh,i in out], 'best_rows':res[best[5]], 'best_lab':best[2]}, open('/tmp/penopt/combo_out.json','w'))
