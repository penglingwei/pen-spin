import sys, json, time, copy
from pathlib import Path
sys.path.insert(0,'runtime')
import generate_hand_policies as G
CELLS=[('base','hand-4'),('thick-base','hand-1'),('thick-base','hand-4'),('thick-base','hand-5'),
       ('thick-adj','hand-1'),('thick-adj','hand-4'),('thick-adj','hand-5')]
B=list(range(845486,845614))
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[float(f['factor']) for f in h['factors']] for h in rob['hands']}
    out={}; t0=time.time()
    for cfg,hid in CELLS:
        pre=G.params_from_script(Path('/tmp/penopt/backup_ckpt')/G.script_name(cfg,hid)); pre.pop('fine_phase',None)
        cur=int(pre.get('hold',6)); holds=sorted(set([6,10,12,14,cur]))
        cands=[]
        for h in holds:
            q=copy.deepcopy(pre); q['hold']=h; q['holds']=[h]*8; cands.append(q)
        with G.EvalPool(cfg,hid,F[hid],workers=10) as pool:
            res=pool.eval(cands, seeds=B)
        vals={h:sum(1 for r in rows if r[1]) for h,rows in zip(holds,res)}
        out[f'{cfg}:{hid}']=vals
        print(f'{cfg}:{hid} cur={cur} ' + ' '.join(f'h{h}={vals[h]}' for h in holds),flush=True)
    json.dump(out,open('/tmp/penopt/gen_holds_B.json','w'),indent=1)
