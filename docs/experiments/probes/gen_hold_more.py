import sys, json, time, copy
from pathlib import Path
sys.path.insert(0,'runtime')
import generate_hand_policies as G
A=list(range(845358,845486)); B=list(range(845486,845614))
CASES=[('base','hand-4',[14,16,18,20,24]),('thick-base','hand-4',[12,16,18,20,24]),('thick-adj','hand-4',[14,16,18,20,24]),
       ('thick-base','hand-5',[8,9,10]),('base','hand-5',[7,8]),('thick-adj','hand-5',[7,8,9])]
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[float(f['factor']) for f in h['factors']] for h in rob['hands']}
    out={}; t0=time.time()
    for cfg,hid,holds in CASES:
        pre=G.params_from_script(Path('/tmp/penopt/backup_ckpt')/G.script_name(cfg,hid)); pre.pop('fine_phase',None)
        cands=[]
        for h in holds:
            q=copy.deepcopy(pre); q['hold']=h; q['holds']=[h]*8; cands.append(q)
        with G.EvalPool(cfg,hid,F[hid],workers=10) as pool:
            ra=pool.eval(cands, seeds=A); rb=pool.eval(cands, seeds=B)
        vals={h:(sum(1 for r in a if r[1]),sum(1 for r in b if r[1])) for h,a,b in zip(holds,ra,rb)}
        out[f'{cfg}:{hid}']=vals
        print(f'{cfg}:{hid} ' + ' '.join(f'h{h}={vals[h][0]}+{vals[h][1]}={vals[h][0]+vals[h][1]}' for h in holds), f'({time.time()-t0:.0f}s)',flush=True)
    json.dump(out,open('/tmp/penopt/gen_hold_more.json','w'),indent=1)
