import sys, json, time, copy
from pathlib import Path
sys.path.insert(0,'runtime')
import generate_hand_policies as G
C=list(range(845614,845742)); D=list(range(845742,845870)); E=list(range(845870,845998))
CASES=[
 ('base','hand-5',[7,8],[('C',C),('D',D),('E',E)]),
 ('thick-adj','hand-5',[7,8,9],[('C',C)]),
 ('thick-base','hand-5',[9],[('C',C),('D',D),('E',E)]),
 ('thick-adj','hand-4',[14,16],[('C',C),('D',D),('E',E)]),
 ('base','hand-2',[10,11],[('C',C)]),
 ('thick-base','hand-2',[10,11,12],[('C',C)]),
]
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[float(f['factor']) for f in h['factors']] for h in rob['hands']}
    out={}; t0=time.time()
    for cfg,hid,holds,sets in CASES:
        pre=G.params_from_script(Path('/tmp/penopt/backup_ckpt')/G.script_name(cfg,hid)); pre.pop('fine_phase',None)
        cands=[]
        for h in holds:
            q=copy.deepcopy(pre); q['hold']=h; q['holds']=[h]*8; cands.append(q)
        with G.EvalPool(cfg,hid,F[hid],workers=10) as pool:
            for sn,seeds in sets:
                res=pool.eval(cands, seeds=seeds)
                for h,rows in zip(holds,res):
                    out[f'{cfg}:{hid}:h{h}:{sn}']=sum(1 for r in rows if r[1])
        print(cfg,hid,' '.join(f'h{h}[{",".join(sn+"="+str(out[f"{cfg}:{hid}:h{h}:{sn}"]) for sn,_ in sets)}]' for h in holds), f'({time.time()-t0:.0f}s)',flush=True)
    json.dump(out,open('/tmp/penopt/gen_hold_final.json','w'),indent=1)
