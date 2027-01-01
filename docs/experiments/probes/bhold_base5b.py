import sys, json, time, copy
from pathlib import Path
import numpy as np, mujoco
sys.path.insert(0,'runtime')
import generate_hand_policies as G, simulate
A=list(range(845358,845486)); B=list(range(845486,845614)); C=list(range(845614,845742)); D=list(range(845742,845870)); E=list(range(845870,845998))
SEL=A+B+C
def buckets_for(cfg, seeds):
    m,_=simulate.load_scene(str(G.SCENE), G.CFG_SPECS[cfg]['thick']); d=mujoco.MjData(m)
    out={}
    for s in seeds:
        eye=simulate.drop(m,d,s); b,sub,r=G._bucket_sub(eye); out[s]=b
    return out
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text()); F={h['id']:[float(f['factor']) for f in h['factors']] for h in rob['hands']}
    cfg,hid='base','hand-5'
    p=json.load(open(G.STATE_DIR/f'{cfg}__{hid}.json'))['params']; p=copy.deepcopy(p); p.pop('fine_phase',None)
    cur_bh=[7,9,7,7,7,8,7,8]
    bmap=buckets_for(cfg, SEL); groups={b:[s for s in SEL if bmap[s]==b] for b in range(8)}
    tests={1:[9,10,11,12],5:[8,9,10,11],7:[8,9,10,11,12]}
    t0=time.time(); pairs=[]; keys=[]
    for b,hs in tests.items():
        for h in hs:
            q=copy.deepcopy(p); q['hold']=7; q['holds']=[7]*8; bh=list(cur_bh); bh[b]=h; q['bucket_hold']=bh
            pairs.append((q, groups[b])); keys.append((b,h))
    with G.EvalPool(cfg,hid,F[hid],workers=10) as pool:
        res=pool.eval_pairs(pairs, chunk=2)
        sc={(b,h):sum(1 for r in rows if r[1]) for (b,h),rows in zip(keys,res)}
        print('scores', {k:v for k,v in sc.items()}, flush=True)
        new_bh=list(cur_bh)
        for b,hs in tests.items():
            new_bh[b]=max(hs, key=lambda h:(sc[(b,h)], h==cur_bh[b], -abs(h-cur_bh[b]), -h))
        print('new bucket_hold', new_bh, flush=True)
        q=copy.deepcopy(p); q['hold']=7; q['holds']=[7]*8; q['bucket_hold']=new_bh
        sel=pool.eval([q], seeds=SEL)[0]; de=pool.eval([q], seeds=D+E)[0]
        print('selection',sum(1 for r in sel if r[1]),'/',len(SEL),' D+E',sum(1 for r in de if r[1]),'/',len(D+E),f'({time.time()-t0:.0f}s)',flush=True)
        json.dump({'bucket_hold':new_bh,'scores':{f'{b}:{h}':v for (b,h),v in sc.items()},'sel':sum(1 for r in sel if r[1]),'test':sum(1 for r in de if r[1])}, open('/tmp/penopt/bhold_base5b.json','w'), indent=1)
