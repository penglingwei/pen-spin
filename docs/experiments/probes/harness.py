import json, math, sys, time, os
from pathlib import Path
import numpy as np
ROOT = Path('/Users/penglingwei/Documents/heuristic-learning/pen-spin')
sys.path.insert(0, str(ROOT/'runtime'))
sys.path.insert(0, '/tmp/penopt')
import simulate, fast

ROBUST = json.loads((ROOT/'data/robustness.json').read_text())
FACTORS = {h['id']: [f['factor'] for f in h['factors']] for h in ROBUST['hands']}
FACTORS['nominal'] = [1.0]*22
SEEDS = list(range(845230, 845358))

def orig_P():
    src = (ROOT/'runtime/policies/365b.py').read_text()
    table = src.split("for c in'")[1].split("'[int")[0]
    vals = np.array([((ord(c)+26)%226-127)*.014 for c in table])
    return np.stack([[vals[8*j+s] for j in range(22)] for s in range(8)])

def init_C(P=None, mode='orig'):
    P = orig_P() if P is None else P
    C = np.empty((8,8,22))
    for b in range(8):
        for k in range(8):
            C[b,k] = P[(b+k)%8]
    return C

def player_from_C(C, bucket=None):
    C = np.asarray(C, float)
    def f(eye):
        base = fast.base_phase(eye)
        q = base % 48
        b = int(q / 6)
        r = q - 6 * b
        arr = C[b] if bucket is None else C
        loop = np.array([arr[int((r + i) / 6) % 8] for i in range(48)])
        return np.zeros((0,22)), loop
    return f

# ---------------- worker pool ----------------
_HAND = None
_COUNTER = 0

def _init_worker(hand, thick):
    global _HAND
    import mujoco
    m, fr = fast.hand_model(hand, thick)
    d = mujoco.MjData(m)
    _HAND = (m, d, fr)

def _eval_one(args):
    cid, C, seeds, bucket, maxtime = args
    m, d, fr = _HAND
    out = []
    for seed in seeds:
        r = fast.run_targets(m, d, fr, player_from_C(C, bucket), seed, stop_on_hit=True, max_time=maxtime)
        out.append((seed, r['passed'], r['turns'], r['touched'], r['touchTime'], r['hitTime'], r['startPose'], r['warning']))
    return cid, out

class Pool:
    def __init__(self, hand='hand-1', thick=False, workers=10):
        self.workers = workers
        self.pool = None
        self.hand = hand
        self.thick = thick
    def __enter__(self):
        import multiprocessing as mp
        self.pool = mp.get_context('spawn').Pool(self.workers, initializer=_init_worker, initargs=(self.hand, self.thick))
        return self
    def __exit__(self, *a):
        self.pool.close(); self.pool.join()
    def eval(self, cands, seeds=SEEDS, maxtime=None):
        """cands: list of (C, bucket) or (cid, C, bucket). Returns list of rows-dicts per candidate."""
        tasks = []
        for i, c in enumerate(cands):
            if isinstance(c, tuple):
                if len(c) == 2:
                    cid, (C, bucket) = i, c
                else:
                    cid, C, bucket = c
            else:
                cid, C, bucket = i, c, None
            tasks.append((cid, np.asarray(C, float), seeds, bucket, maxtime))
        results = {}
        for cid, rows in self.pool.imap_unordered(_eval_one, tasks):
            results[cid] = rows
        return results

def eval_sharded(pool, C, seeds=SEEDS, bucket=None, shards=None):
    """Evaluate one candidate across seeds, sharded over pool workers. Returns rows sorted by seed."""
    shards = shards or pool.workers
    parts = [seeds[i::shards] for i in range(shards)]
    tasks = [(0, np.asarray(C, float), part, bucket, None) for part in parts if part]
    rows = []
    # use pool directly because eval() maps cid->rows and would collide; call _eval_one via imap
    for cid, rr in pool.pool.imap_unordered(_eval_one, tasks):
        rows.extend(rr)
    rows.sort(key=lambda r: r[0])
    return rows

def eval_dynamic(pool, cands, seeds=SEEDS, chunk=4, maxtime=None):
    """Evaluate candidates with dynamic seed-chunk scheduling. cands: list of C or (C,bucket). Returns dict cid->rows sorted by seed."""
    tasks=[]
    for i,c in enumerate(cands):
        if isinstance(c, tuple):
            if len(c)==2: C,bucket=c
            else: _,C,bucket=c
        else:
            C,bucket=c,None
        C=np.asarray(C,float)
        for j in range(0,len(seeds),chunk):
            tasks.append((i, C, seeds[j:j+chunk], bucket, maxtime))
    buckets={}
    for cid, rr in pool.pool.imap_unordered(_eval_one, tasks):
        buckets.setdefault(cid,[]).extend(rr)
    return {cid: sorted(rows, key=lambda r:r[0]) for cid,rows in buckets.items()}
