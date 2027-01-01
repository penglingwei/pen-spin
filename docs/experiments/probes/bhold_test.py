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
    p['hold']=7; p['holds']=[7]*8
    bmap=buckets_for(cfg, SEL); groups={b:[s for s in SEL if bmap[s]==b] for b in range(8)}
    print('bucket sizes', {b:len(groups[b]) for b in range(8)}, flush=True)
    holds=[6,7,8,9]; t0=time.time(); pairs=[]; keys=[]
    for b in range(8):
        for h in holds:
            q=copy.deepcopy(p); q['hold']=7; q['holds']=[7]*8; q['bucket_hold']=[h]*8
            pairs.append((q, groups[b])); keys.append((b,h))
    with G.EvalPool(cfg,hid,F[hid],workers=10) as pool:
        res=pool.eval_pairs(pairs, chunk=2)
        passes={}
        for (b,h), rows in zip(keys,res):
            passes[(b,h)]=sum(1 for r in rows if r[1])
        bh=[]
        for b in range(8):
            best=max(holds, key=lambda h:(passes[(b,h)], h==7, -abs(h-7), -h))
            bh.append(best)
        print('per-bucket passes', {(b,h):passes[(b,h)] for b,h in passes}, flush=True)
        print('chosen bucket_hold', bh, flush=True)
        q=copy.deepcopy(p); q['bucket_hold']=bh
        sel=pool.eval([q], seeds=SEL)[0]; de=pool.eval([q], seeds=D+E)[0]
        print('selection', sum(1 for r in sel if r[1]),'/',len(SEL),' test D+E', sum(1 for r in de if r[1]),'/',len(D+E), 'elapsed',round(time.time()-t0,0),'s', flush=True)
        json.dump({'chosen':bh,'passes':{f'{b}:{h}':v for (b,h),v in passes.items()},'sel':sum(1 for r in sel if r[1]),'test':sum(1 for r in de if r[1])}, open('/tmp/penopt/bhold_base5.json','w'), indent=1)
