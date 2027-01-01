import sys, json, copy, time
from pathlib import Path
sys.path.insert(0,'runtime')
import generate_hand_policies as G
D=list(range(845742,845870)); E=list(range(845870,845998))
SAMPLE=D[:16]+E[:16]
OFFS8=[0,6,12,18,24,30,36,42]
OFFS16=[0,3,6,9,12,15,18,21,24,27,30,33,36,39,42,45]
if __name__=='__main__':
    rob=json.load(open('data/robustness.json')); F={h['id']:[float(f['factor']) for f in h['factors']] for h in rob['hands']}
    t0=time.time()
    for cfg,hid,offs in [('thick-adj','hand-4',OFFS8),('base','hand-5',OFFS8),('base','hand-4',OFFS16)]:
        p=G.params_from_script(Path('runtime/policies/generalized')/G.script_name(cfg,hid)); p.pop('fine_phase',None)
        cands=[]
        for o in offs:
            q=copy.deepcopy(p); q['phase']=[(int(x)+o)%48 for x in q['phase']]; cands.append(q)
        with G.EvalPool(cfg,hid,F[hid],workers=10) as pool:
            res=pool.eval(cands, seeds=SAMPLE)
        per=[sum(1 for r in rows if r[1]) for rows in res]
        union=sum(1 for i in range(len(SAMPLE)) if any(rows[i][1] for rows in res))
        print(f'{cfg}:{hid} n_off={len(offs)} per={per} union={union}/{len(SAMPLE)} ({union/len(SAMPLE)*100:.1f}%)', flush=True)
        print('  elapsed',round(time.time()-t0),'s',flush=True)
