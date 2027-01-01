import sys, json, time, copy
from pathlib import Path
import numpy as np
sys.path.insert(0,'/tmp/penopt')
import harness, fast, buckets, simulate, mujoco

ROOT=Path('/Users/penglingwei/Documents/heuristic-learning/pen-spin')
ROB=json.loads((ROOT/'data/robustness.json').read_text())
FACT={h['id']:[f['factor'] for f in h['factors']] for h in ROB['hands']}
SEEDS=list(range(845230,845358))
FINGERS={'index':[0,1,2,3],'little':[4,5,6,7,8],'middle':[9,10,11,12],'ring':[13,14,15,16],'thumb':[17,18,19,20,21]}
FINGER_ORDER=['index','little','middle','ring','thumb']
FINGER_OF_JOINT=[0,0,0,0, 1,1,1,1,1, 2,2,2,2, 3,3,3,3, 4,4,4,4,4]
CFG={'base':('365b.py',False),'thick-base':('365b.py',True),'thick-adj':('365b-thick.py',True)}
ZERO_CELLS=[('base','hand-2'),('base','hand-3'),('base','hand-4'),('base','hand-5'),
            ('thick-base','hand-1'),('thick-base','hand-2'),('thick-base','hand-3'),('thick-base','hand-4'),('thick-base','hand-5'),
            ('thick-adj','hand-1'),('thick-adj','hand-2'),('thick-adj','hand-3'),('thick-adj','hand-4'),('thick-adj','hand-5')]

def decode_P(script):
    src=(ROOT/'runtime/policies'/script).read_text()
    tab=src.split("for c in'")[1].split("'[int")[0]
    vals=[((ord(c)+26)%226-127)*.014 for c in tab]
    return np.stack([[vals[8*j+s] for j in range(22)] for s in range(8)])

def default_params():
    return {
        'scales':[1.0]*8,
        'gain':[1.0]*5,
        'bucket_gain':[[1.0]*5 for _ in range(8)],
        'sub_gain':[[1.0]*5 for _ in range(64)],
        'sub_scale':[1.0]*64,
        'phase':[0]*64,
    }

def seed_bucket_sub():
    E=buckets.eye_table('hand-1')
    out={}
    for s in SEEDS:
        eye=E[s]; q=fast.base_phase(eye)%48; b=int(q/6); r=q-6*b
        e2=eye[2]; hb=0 if e2<0.214 else (1 if e2<0.228 else (2 if e2<0.240 else 3))
        sub=b*8+(4 if eye[3]>=0 else 0)+hb
        out[s]=(b,sub,r,eye)
    return out

BUCKET_SEEDS={}
SUB_SEEDS={}
for _s,(_b,_sub,_r,_e) in seed_bucket_sub().items():
    BUCKET_SEEDS.setdefault(_b,[]).append(_s)
    SUB_SEEDS.setdefault(_sub,[]).append(_s)
for d in (BUCKET_SEEDS,SUB_SEEDS):
    for k in d: d[k].sort()

def strat_subset(per_bucket=6):
    out=[]
    for b in range(8):
        ss=BUCKET_SEEDS[b]; n=len(ss)
        idxs=sorted(set(int(round(i*(n-1)/(per_bucket-1))) for i in range(per_bucket)))
        out.extend(ss[i] for i in idxs)
    return sorted(out)

def build_tables(P, params):
    """Return list of 64 tables (8x22), canonical op order matching generated script."""
    g22=[params['gain'][FINGER_OF_JOINT[j]] for j in range(22)]
    out=[]
    for sub in range(64):
        b=sub//8; bg=params['bucket_gain'][b]; ks=params['scales'][b]
        sg=params['sub_gain'][sub]; ss=params['sub_scale'][sub]
        rows=[]
        for k in range(8):
            pose=P[(b+k)%8]
            rows.append([((((float(pose[j])*g22[j])*bg[FINGER_OF_JOINT[j]])*ks)*sg[FINGER_OF_JOINT[j]])*ss for j in range(22)])
        out.append(rows)
    return out

def player_from_tables(tables, phase):
    def f(eye):
        base=fast.base_phase(eye)
        q=base%48; b=int(q/6); r=q-6*b
        e2=eye[2]; hb=0 if e2<0.214 else (1 if e2<0.228 else (2 if e2<0.240 else 3))
        sub=b*8+(4 if eye[3]>=0 else 0)+hb
        off=phase[sub]; poses=tables[sub]
        return np.zeros((0,22)), np.array([poses[int((off+r+i)/6)%8] for i in range(48)])
    return f

def score(row):
    seed,passed,turns,touched,touchTime,hitTime,startPose,warning=row
    if passed: return 100.0
    if warning or not touched: return 0.0
    return min(turns,10.0)+5.0*min(hitTime if hitTime is not None else 60.0,60.0)/60.0

def score_rows(rows): return sum(score(r) for r in rows)
def summarize(rows):
    p=sum(1 for r in rows if r[1])
    return {'passed':p,'total':len(rows),'score':round(score_rows(rows),1),
            'turns':round(sum(r[2] for r in rows),1),
            'maxHit':round(max((r[5] if r[5] is not None else 60.0) for r in rows),1) if rows else 0}

# ---------------- worker pool ----------------
_P=None
def _init(hand, thick, base_script):
    global _P
    m, fr = fast.hand_model(hand, thick)
    d = mujoco.MjData(m)
    P = decode_P(base_script)
    _P = (m, d, fr, P)

def _eval_task(args):
    cid, params, seeds = args
    m, d, fr, P = _P
    tables=build_tables(P, params)
    player=player_from_tables(tables, params['phase'])
    out=[]
    for seed in seeds:
        r=fast.run_targets(m, d, fr, player, seed, stop_on_hit=True)
        out.append((seed, r['passed'], r['turns'], r['touched'], r['touchTime'], r['hitTime'], r['startPose'], r['warning']))
    return cid, out

class Pool:
    def __init__(self, hand, thick, base_script, workers=10):
        self.hand=hand; self.thick=thick; self.base_script=base_script; self.workers=workers
        self.pool=None
    def __enter__(self):
        import multiprocessing as mp
        self.pool=mp.get_context('spawn').Pool(self.workers, initializer=_init, initargs=(self.hand,self.thick,self.base_script))
        return self
    def __exit__(self,*a):
        self.pool.close(); self.pool.join()
    def eval(self, cands, seeds=None, chunk=2, ret_rows=False):
        """cands: list of params dicts. Returns list of row-lists (sorted by seed)."""
        seeds=seeds or SEEDS
        tasks=[]
        for i,p in enumerate(cands):
            for j in range(0,len(seeds),chunk):
                tasks.append((i,p,seeds[j:j+chunk]))
        acc={}
        for cid, rr in self.pool.imap_unordered(_eval_task, tasks):
            acc.setdefault(cid,[]).extend(rr)
        return [sorted(acc[i], key=lambda r:r[0]) for i in range(len(cands))]

def norm_rows(rows):
    out=[]
    for r in rows:
        if isinstance(r, dict):
            out.append((r['seed'],r['passed'],r['turns'],r['touched'],r['touchTime'],r['hitTime'],r['startPose'],r['warning']))
        else: out.append(r)
    return out
