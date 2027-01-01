import sys, json, time
from pathlib import Path
sys.path.insert(0,'runtime')
import generate_hand_policies as G
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[float(f['factor']) for f in h['factors']] for h in rob['hands']}
    seeds=list(range(845358,845486))  # held-out set 1 (hand-1 paper used this range)
    cells=[('base','hand-2'),('base','hand-4'),('base','hand-5'),
           ('thick-base','hand-1'),('thick-base','hand-2'),('thick-base','hand-4'),('thick-base','hand-5'),
           ('thick-adj','hand-1'),('thick-adj','hand-2'),('thick-adj','hand-4'),('thick-adj','hand-5')]
    t0=time.time(); out={}
    for cfg,hid in cells:
        sm=G.script_name(cfg,hid)
        cur_path=G.HERE/'policies'/sm
        pre_path=Path('/tmp/penopt/backup_ckpt')/sm
        cur_p=G.params_from_script(cur_path)
        pre_p=G.params_from_script(pre_path) if pre_path.exists() else None
        with G.EvalPool(cfg,hid,F[hid],workers=10) as pool:
            cur=pool.eval([cur_p], seeds=seeds)[0]
            pre=pool.eval([pre_p], seeds=seeds)[0] if pre_p else None
        cp=sum(1 for r in cur if r[1]); pp=sum(1 for r in pre if r[1]) if pre else None
        out[(cfg,hid)]={'current':cp,'pre_fine':pp}
        print(f'{cfg}:{hid} holdout {cp}/{len(seeds)} ({cp/len(seeds)*100:.1f}%)' + (f' | pre-fine {pp}/{len(seeds)} ({pp/len(seeds)*100:.1f}%)' if pre else ' | pre-fine n/a'), flush=True)
    json.dump({f'{k[0]}:{k[1]}':v for k,v in out.items()}, open('/tmp/penopt/holdout_result.json','w'))
    print('done',round(time.time()-t0,1),'s',flush=True)
