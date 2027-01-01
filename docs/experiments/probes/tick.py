import sys, math
import numpy as np
sys.path.insert(0, '/tmp/penopt')
import fast, simulate, harness, policy_model, buckets

def player_tick(C_b, off):
    """Start the 8-pose cycle at absolute tick offset `off` (0..47) in the
    seed's own r = base % 6 phase: loop[i] = C_b[((off + floor(r+i))//6) % 8].
    off = 6*q reproduces a pose-level rotation q."""
    C_b = np.asarray(C_b, float)
    cyc = np.empty((48, 22))
    for t in range(48):
        cyc[t] = C_b[t // 6]
    def f(eye):
        r = fast.base_phase(eye) % 6
        loop = np.array([cyc[int(off + r + i) % 48] for i in range(48)])
        return np.zeros((0, 22)), loop
    return f

def _init_worker(hand):
    import mujoco
    m, fr = fast.hand_model(hand)
    d = mujoco.MjData(m)
    global _HAND
    _HAND = (m, d, fr)

def _eval_tick(args):
    cid, C_b, off, seeds = args
    m, d, fr = _HAND
    out = []
    for seed in seeds:
        r = fast.run_targets(m, d, fr, player_tick(C_b, off), seed, stop_on_hit=True)
        out.append((seed, r['passed'], r['turns'], r['touched'], r['touchTime'], r['hitTime'], r['startPose'], r['warning']))
    return cid, out

def eval_tick_tasks(tasks, workers=10):
    """tasks: list of (cid, C_b, off, seeds). Returns {cid: rows}."""
    import multiprocessing as mp
    with mp.get_context('spawn').Pool(workers, initializer=_init_worker, initargs=('hand-1',)) as pool:
        res = {}
        for cid, rows in pool.imap_unordered(_eval_tick, tasks):
            res[cid] = rows
        return res
