import sys, json, time
from pathlib import Path
sys.path.insert(0,'runtime')
import generate_hand_policies as G
CELLS=[('base','hand-2'),('base','hand-4'),('base','hand-5'),
       ('thick-base','hand-1'),('thick-base','hand-2'),('thick-base','hand-4'),('thick-base','hand-5'),
       ('thick-adj','hand-1'),('thick-adj','hand-2'),('thick-adj','hand-4'),('thick-adj','hand-5')]
SETS={'A':list(range(845358,845486)),'D':list(range(845742,845870))}
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[float(f['factor']) for f in h['factors']] for h in rob['hands']}
    out={}; t0=time.time()
    for cfg,hid in CELLS:
        sm=G.script_name(cfg,hid)
        pre=G.params_from_script(Path('/tmp/penopt/backup_ckpt')/sm)
        pre.pop('fine_phase',None)
        with G.EvalPool(cfg,hid,F[hid],workers=10) as pool:
            for sn,seeds in SETS.items():
                rows=pool.eval([pre], seeds=seeds)[0]
                out[f'{cfg}:{hid}:{sn}']=sum(1 for r in rows if r[1])
        a=out[f'{cfg}:{hid}:A']; d=out[f'{cfg}:{hid}:D']
        print(f'{cfg}:{hid}  A(val) {a}/128 ({a/128*100:.1f}%)  D(test) {d}/128 ({d/128*100:.1f}%)',flush=True)
    for sn in SETS:
        tot=sum(out[f'{c}:{h}:{sn}'] for c,h in CELLS); print(sn,'avg',round(tot/(len(CELLS)*128)*100,1),'done',round(time.time()-t0,1),flush=True)
    json.dump(out,open('/tmp/penopt/gen_base.json','w'),indent=1)
