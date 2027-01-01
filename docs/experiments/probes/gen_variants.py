import sys, json, time, copy
from pathlib import Path
sys.path.insert(0,'runtime')
import generate_hand_policies as G
CELLS=[('base','hand-2'),('base','hand-4'),('base','hand-5'),
       ('thick-base','hand-1'),('thick-base','hand-2'),('thick-base','hand-4'),('thick-base','hand-5'),
       ('thick-adj','hand-1'),('thick-adj','hand-2'),('thick-adj','hand-4'),('thick-adj','hand-5')]
A=list(range(845358,845486))
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[float(f['factor']) for f in h['factors']] for h in rob['hands']}
    def variant(p,mode):
        q=copy.deepcopy(p); q.pop('fine_phase',None)
        if mode in ('phase0','global'):
            q['phase']=[0]*64
        if mode in ('nosub','nosub_phase0','global'):
            q['sub_gain']=[[1.0]*5 for _ in range(64)]; q['sub_scale']=[1.0]*64
        if mode=='global':
            q['bucket_gain']=[[1.0]*5 for _ in range(8)]
        return q
    modes=['base','phase0','nosub','nosub_phase0','global']
    out={m:{} for m in modes}; t0=time.time()
    for cfg,hid in CELLS:
        pre=G.params_from_script(Path('/tmp/penopt/backup_ckpt')/G.script_name(cfg,hid)); pre.pop('fine_phase',None)
        with G.EvalPool(cfg,hid,F[hid],workers=10) as pool:
            for m in modes:
                rows=pool.eval([variant(pre,m)], seeds=A)[0]
                out[m][f'{cfg}:{hid}']=sum(1 for r in rows if r[1])
        print(f'{cfg}:{hid} ' + ' '.join(f'{m}={out[m][f"{cfg}:{hid}"]}' for m in modes) + f' ({time.time()-t0:.0f}s)',flush=True)
    for m in modes:
        tot=sum(out[m].values()); print(m,'A avg',round(tot/(len(CELLS)*128)*100,1),'%',flush=True)
    json.dump(out,open('/tmp/penopt/gen_variants_A.json','w'),indent=1)
