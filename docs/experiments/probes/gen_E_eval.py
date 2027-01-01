import sys, json, time, copy
from pathlib import Path
sys.path.insert(0,'runtime')
import generate_hand_policies as G
CELLS=[('base','hand-2'),('base','hand-4'),('base','hand-5'),
       ('thick-base','hand-1'),('thick-base','hand-2'),('thick-base','hand-4'),('thick-base','hand-5'),
       ('thick-adj','hand-1'),('thick-adj','hand-2'),('thick-adj','hand-4'),('thick-adj','hand-5')]
D=list(range(845742,845870)); E=list(range(845870,845998))
CHANGED={('base','hand-2'):[10],('base','hand-5'):[10],('thick-base','hand-2'):[12],('thick-adj','hand-5'):[6,10,12]}
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[float(f['factor']) for f in h['factors']] for h in rob['hands']}
    out={}; t0=time.time()
    for cfg,hid in CELLS:
        pre=G.params_from_script(Path('/tmp/penopt/backup_ckpt')/G.script_name(cfg,hid)); pre.pop('fine_phase',None)
        cur=int(pre.get('hold',6))
        with G.EvalPool(cfg,hid,F[hid],workers=10) as pool:
            out[f'{cfg}:{hid}:base:E']=sum(1 for r in pool.eval([pre], seeds=E)[0] if r[1])
            if (cfg,hid) in CHANGED:
                for h in CHANGED[(cfg,hid)]:
                    q=copy.deepcopy(pre); q['hold']=h; q['holds']=[h]*8
                    if h!=cur:
                        out[f'{cfg}:{hid}:h{h}:D']=sum(1 for r in pool.eval([q], seeds=D)[0] if r[1])
                    out[f'{cfg}:{hid}:h{h}:E']=sum(1 for r in pool.eval([q], seeds=E)[0] if r[1])
        print(f'{cfg}:{hid} base E={out[f"{cfg}:{hid}:base:E"]} ' + ' '.join(f'{k.split(":")[-2]}={v}' for k,v in out.items() if k.startswith(f'{cfg}:{hid}:h')), f'({time.time()-t0:.0f}s)',flush=True)
    bas=sum(out[f'{c}:{h}:base:E'] for c,h in CELLS); print('baseline E avg',round(bas/(len(CELLS)*128)*100,1),'%',flush=True)
    json.dump(out,open('/tmp/penopt/gen_E_eval.json','w'),indent=1)
