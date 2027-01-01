import sys, json, time, copy
from pathlib import Path
sys.path.insert(0,'runtime')
import generate_hand_policies as G
CASES=[('base','hand-2'),('base','hand-5'),('thick-base','hand-2'),('thick-adj','hand-5')]
HOLDS=[8,9,11,13]
B=list(range(845486,845614))
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[float(f['factor']) for f in h['factors']] for h in rob['hands']}
    t0=time.time()
    for cfg,hid in CASES:
        pre=G.params_from_script(Path('/tmp/penopt/backup_ckpt')/G.script_name(cfg,hid)); pre.pop('fine_phase',None)
        cands=[]
        for h in HOLDS:
            q=copy.deepcopy(pre); q['hold']=h; q['holds']=[h]*8; cands.append(q)
        with G.EvalPool(cfg,hid,F[hid],workers=10) as pool:
            res=pool.eval(cands, seeds=B)
        vals={h:sum(1 for r in rows if r[1]) for h,rows in zip(HOLDS,res)}
        print(f'{cfg}:{hid} B ' + ' '.join(f'h{h}={vals[h]}' for h in HOLDS), f'({time.time()-t0:.0f}s)',flush=True)
