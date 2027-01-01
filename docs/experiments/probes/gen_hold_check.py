import sys, json, time, copy
from pathlib import Path
sys.path.insert(0,'runtime')
import generate_hand_policies as G
A=list(range(845358,845486)); D=list(range(845742,845870)); E=list(range(845870,845998))
CASES=[('base','hand-5',[8,10]),('thick-adj','hand-5',[8,9]),('base','hand-2',[11]),('thick-base','hand-2',[11])]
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
            for sn,seeds in [('A',A),('D',D),('E',E)]:
                res=pool.eval(cands, seeds=seeds)
                for h,rows in zip(holds,res):
                    out[f'{cfg}:{hid}:h{h}:{sn}']=sum(1 for r in rows if r[1])
        for h in holds:
            print(f'{cfg}:{hid} h{h} A={out[f"{cfg}:{hid}:h{h}:A"]} D={out[f"{cfg}:{hid}:h{h}:D"]} E={out[f"{cfg}:{hid}:h{h}:E"]}',flush=True)
        print('  elapsed',round(time.time()-t0,0),'s',flush=True)
    json.dump(out,open('/tmp/penopt/gen_hold_check.json','w'),indent=1)
