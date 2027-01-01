import sys, json, time, copy
from pathlib import Path
sys.path.insert(0,'runtime')
import generate_hand_policies as G
CASES=[('base','hand-2',[6,10,14]),('base','hand-5',[6,10,14]),('thick-base','hand-2',[10,12,14]),('thick-adj','hand-2',[12,14])]
SETS={'B':list(range(845486,845614)),'D':list(range(845742,845870))}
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
            for sn,seeds in SETS.items():
                res=pool.eval(cands, seeds=seeds)
                out[f'{cfg}:{hid}:{sn}']={h:sum(1 for r in rows if r[1]) for h,rows in zip(holds,res)}
        print(cfg,hid,'B:',out[f'{cfg}:{hid}:B'],'D:',out[f'{cfg}:{hid}:D'],f'({time.time()-t0:.0f}s)',flush=True)
    json.dump(out,open('/tmp/penopt/gen_hold_transfer.json','w'),indent=1)
