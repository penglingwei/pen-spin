import sys, json, copy, time
from pathlib import Path
sys.path.insert(0,'runtime')
import generate_hand_policies as G
A=list(range(845358,845486)); B=list(range(845486,845614)); C=list(range(845614,845742)); D=list(range(845742,845870)); E=list(range(845870,845998))
SEL=A[:16]+B[:16]+C[:16]; TEST=D[:24]+E[:24]
OFFS=[0,6,12,18,24,30,36,42]
CELLS=[('base','hand-4'),('thick-base','hand-4'),('thick-adj','hand-4')]
if __name__=='__main__':
    rob=json.load(open('data/robustness.json')); F={h['id']:[float(f['factor']) for f in h['factors']] for h in rob['hands']}
    t0=time.time()
    for cfg,hid in CELLS:
        p=G.params_from_script(Path('runtime/policies/generalized')/G.script_name(cfg,hid)); p.pop('fine_phase',None)
        cands=[]
        for o in OFFS:
            q=copy.deepcopy(p); q['phase']=[(int(x)+o)%48 for x in q['phase']]; cands.append(q)
        with G.EvalPool(cfg,hid,F[hid],workers=10) as pool:
            rs=pool.eval(cands, seeds=SEL); rt=pool.eval(cands, seeds=TEST)
        ps=[sum(1 for r in rows if r[1]) for rows in rs]
        pt=[sum(1 for r in rows if r[1]) for rows in rt]
        print(f'{cfg}:{hid} SEL48 {dict(zip(OFFS,ps))} | TEST48 {dict(zip(OFFS,pt))} [{time.time()-t0:.0f}s]', flush=True)
