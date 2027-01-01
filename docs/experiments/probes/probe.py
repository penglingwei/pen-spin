import sys, json, time, runpy
from pathlib import Path
import numpy as np
sys.path.insert(0,'/tmp/penopt')
import harness, fast, simulate, robustness

ROOT=Path('/Users/penglingwei/Documents/heuristic-learning/pen-spin')
ROB=json.loads((ROOT/'data/robustness.json').read_text())
SEEDS=list(range(845230,845358))
SUBSET=SEEDS[::4]  # 32 seeds

def decode_P(script):
    src=(ROOT/'runtime/policies'/script).read_text()
    tab=src.split("for c in'")[1].split("'[int")[0]
    vals=[((ord(c)+26)%226-127)*.014 for c in tab]
    return np.stack([[vals[8*j+s] for j in range(22)] for s in range(8)])

CELLS=[('base','hand-2'),('base','hand-3'),('base','hand-4'),('base','hand-5'),
       ('thick-base','hand-1'),('thick-base','hand-2'),('thick-base','hand-3'),('thick-base','hand-4'),('thick-base','hand-5'),
       ('thick-adj','hand-1'),('thick-adj','hand-2'),('thick-adj','hand-3'),('thick-adj','hand-4'),('thick-adj','hand-5')]
CFG={'base':('365b.py',False),'thick-base':('365b.py',True),'thick-adj':('365b-thick.py',True)}

if __name__=='__main__':
    t0=time.time()
    P16=decode_P('365b.py'); Pth=decode_P('365b-thick.py')
    ks=[0.94,0.96,0.98,1.0,1.02,1.04,1.06]
    for cid,hand in CELLS:
        script,thick=CFG[cid]
        P=Pth if script=='365b-thick.py' else P16
        C0=harness.init_C(P)
        cands=[C0*k for k in ks]
        with harness.Pool(hand, thick, workers=8) as pool:
            res=harness.eval_dynamic(pool, cands, seeds=SUBSET, chunk=2)
        row=[]
        for i,k in enumerate(ks):
            rows=res[i]
            p=sum(1 for r in rows if r[1])
            turns=sum(r[2] for r in rows)
            row.append((k,p,round(turns,1)))
        print(f'{cid:10s} {hand}: '+' | '.join(f'k{k:.2f}:{p}p {tu}t' for k,p,tu in row), flush=True)
    print('elapsed %.1fs'%(time.time()-t0), flush=True)
