import sys, json, time, copy
from pathlib import Path
sys.path.insert(0,'runtime')
import generate_hand_policies as G
CELLS=[('base','hand-2'),('base','hand-4'),('base','hand-5'),
       ('thick-base','hand-1'),('thick-base','hand-2'),('thick-base','hand-4'),('thick-base','hand-5'),
       ('thick-adj','hand-1'),('thick-adj','hand-2'),('thick-adj','hand-4'),('thick-adj','hand-5')]
SEL={('base','hand-2'):11,('base','hand-5'):7,('thick-base','hand-2'):11,('thick-base','hand-5'):9,('thick-adj','hand-5'):8}
C=list(range(845614,845742))
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[float(f['factor']) for f in h['factors']] for h in rob['hands']}
    out={}; t0=time.time()
    for cfg,hid in CELLS:
        pre=G.params_from_script(Path('/tmp/penopt/backup_ckpt')/G.script_name(cfg,hid)); pre.pop('fine_phase',None)
        cur=int(pre.get('hold',6)); holds=[cur]
        if (cfg,hid) in SEL and SEL[(cfg,hid)] not in holds: holds.append(SEL[(cfg,hid)])
        cands=[]
        for h in holds:
            q=copy.deepcopy(pre); q['hold']=h; q['holds']=[h]*8; cands.append(q)
        with G.EvalPool(cfg,hid,F[hid],workers=10) as pool:
            res=pool.eval(cands, seeds=C)
        for h,rows in zip(holds,res):
            out[f'{cfg}:{hid}:h{h}']=sum(1 for r in rows if r[1])
        print(f'{cfg}:{hid} ' + ' '.join(f'h{h}={out[f"{cfg}:{hid}:h{h}"]}' for h in holds), f'({time.time()-t0:.0f}s)',flush=True)
    json.dump(out,open('/tmp/penopt/gen_C_eval.json','w'),indent=1)
