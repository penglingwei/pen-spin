import sys, json, copy, time
from pathlib import Path
sys.path.insert(0,'runtime')
import generate_hand_policies as G
D=list(range(845742,845870)); E=list(range(845870,845998))
if __name__=='__main__':
    rob=json.load(open('data/robustness.json')); F={h['id']:[float(f['factor']) for f in h['factors']] for h in rob['hands']}
    cfg,hid='base','hand-4'
    p=G.params_from_script(Path('runtime/policies/generalized')/G.script_name(cfg,hid)); p.pop('fine_phase',None)
    q=copy.deepcopy(p); q['phase']=[(int(x)+12)%48 for x in q['phase']]
    t0=time.time()
    with G.EvalPool(cfg,hid,F[hid],workers=10) as pool:
        r0=pool.eval([p], seeds=D+E)[0]; r12=pool.eval([q], seeds=D+E)[0]
    print('D+E baseline',sum(1 for r in r0 if r[1]),'/256','offset12',sum(1 for r in r12 if r[1]),'/256',f'[{time.time()-t0:.0f}s]',flush=True)
