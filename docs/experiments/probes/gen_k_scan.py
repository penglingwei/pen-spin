import sys, json, time, copy
from pathlib import Path
sys.path.insert(0,'runtime')
import generate_hand_policies as G
B=list(range(845486,845614))
KS=[0.93,0.94,0.95,0.96,0.98,0.99,1.00,1.01,1.02]
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[float(f['factor']) for f in h['factors']] for h in rob['hands']}
    pre=G.params_from_script(Path('/tmp/penopt/backup_ckpt')/G.script_name('base','hand-5')); pre.pop('fine_phase',None)
    pre['hold']=7; pre['holds']=[7]*8
    base_scales=list(pre['scales'])  # all 0.97
    cands=[]
    for k in KS:
        q=copy.deepcopy(pre); q['scales']=[k]*8; cands.append(q)
    t0=time.time()
    with G.EvalPool('base','hand-5',F['hand-5'],workers=10) as pool:
        rows=pool.eval(cands, seeds=B)
    for k,r in zip(KS,rows):
        print(f'k={k:.2f} B={sum(1 for x in r if x[1])}/128 turns={sum(x[2] for x in r):.1f}',flush=True)
    print('elapsed',round(time.time()-t0,0),'s')
