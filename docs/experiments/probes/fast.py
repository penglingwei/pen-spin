import json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path('/Users/penglingwei/Documents/heuristic-learning/pen-spin')
sys.path.insert(0, str(ROOT/'runtime'))
import simulate
import mujoco

CONTROL_HZ = simulate.CONTROL_HZ
TICKS = simulate.TICKS

def run_targets(m, d, friction, get_targets, seed, stop_on_hit=True, max_time=None):
    """Replicates simulate.run_drop but policy is a callable get_targets(eye)->(intro,loop) arrays.
    Returns (passed, turns, touched, touchTime, hitTime, startPose, eye, warning, hitStep, turnSeries?)"""
    static, dynamic, speed = friction
    diff = static - dynamic
    m.dof_frictionloss[:22] = static
    eye = simulate.drop(m, d, seed)
    intro, loop = get_targets(eye)
    intro = np.asarray(intro, dtype=float) if len(intro) else np.zeros((0, 22))
    loop = np.asarray(loop, dtype=float)
    if intro.size and intro.shape[1] != 22: raise ValueError('intro shape')
    if loop.ndim != 2 or loop.shape[1] != 22 or loop.shape[0] == 0:
        raise ValueError('bad loop shape')
    (pen,) = np.flatnonzero(m.geom_bodyid == m.nbody - 1)
    r, half = m.geom_size[pen, :2]
    touched = False
    touch_step = None
    substeps = round(1 / (CONTROL_HZ * m.opt.timestep))
    traj = np.empty((TICKS * substeps + 1, 7))
    traj[0] = d.qpos[22:]
    warning = False
    hit_early = False
    step = 0
    nticks = TICKS if max_time is None else min(TICKS, int(max_time * CONTROL_HZ))
    for tick in range(nticks):
        i = tick if tick < len(intro) else len(intro) + (tick - len(intro)) % len(loop)
        d.ctrl[::2] = (intro[i] if tick < len(intro) else loop[(tick - len(intro)) % len(loop)])
        for _ in range(substeps):
            m.dof_frictionloss[:22] = dynamic + diff * np.exp(-((d.qvel[:22] / speed) ** 2))
            mujoco.mj_step(m, d)
            step += 1
            if d.warning.number.any():
                warning = True
                break
            if not touched:
                c = d.contact
                hand = (m.geom_bodyid[c.geom] != 0).all(axis=1)
                if (hand & (c.geom == pen).any(axis=1) & (c.dist <= 0)).any():
                    touched = True
                    touch_step = step
            traj[step] = d.qpos[22:]
            if stop_on_hit:
                q = d.qpos[22:]
                w, qx, qy, qz = q[3], q[4], q[5], q[6]
                az = abs(2 * (qx * qz - w * qy))
                if q[2] - r * np.sqrt(max(0.0, 1 - az * az)) - half * az <= 0:
                    hit_early = True
                    break
        if warning or hit_early:
            break
    if warning:
        return dict(passed=False, turns=0.0, touched=bool(touched), touchTime=None if touch_step is None else round(touch_step*0.005,3), hitTime=None, startPose=simulate.start_pose_for(eye), eye=eye, warning=True, reason='solver-warning')
    t = traj[: step + 1]
    if not np.isfinite(t).all():
        return dict(passed=False, turns=0.0, touched=bool(touched), touchTime=None if touch_step is None else round(touch_step*0.005,3), hitTime=None, startPose=simulate.start_pose_for(eye), eye=eye, warning=True, reason='non-finite')
    x, y, z = simulate.axis(t[:, 3:]).T
    bottom = t[:, 2] - r * np.sqrt(np.maximum(0, 1 - z * z)) - half * abs(z)
    hits = np.flatnonzero(bottom <= 0)
    end = int(hits[0]) if len(hits) else len(t)
    line = x[:end] + 1j * y[:end]
    cross = np.zeros(len(t), dtype=float)
    if len(line) > 1:
        cross[1:end] = (line[:-1].conj() * line[1:]).imag
    cumulative = np.abs(np.cumsum(cross)) / (2 * np.pi)
    turns = float(cumulative[-1])
    hitTime = round(int(hits[0]) * 0.005, 3) if len(hits) else None
    truncated = max_time is not None and nticks < TICKS and not len(hits)
    passed = bool(touched and not len(hits) and turns >= 10 and not truncated)
    return dict(passed=passed, turns=round(turns,4), touched=bool(touched), touchTime=None if touch_step is None else round(touch_step*0.005,3), hitTime=hitTime, startPose=simulate.start_pose_for(eye), eye=eye, warning=False, reason='truncated' if truncated else 'ok')

# original policy player
_src = (ROOT/'runtime/policies/365b.py').read_text()
ORIG_TABLE = np.array(simulate.decode_poses(_src), dtype=float)  # 8x22
ORIG_POSES = [simulate.decode_poses(_src)[k] for k in range(8)]

def player_cycle_fixed_phase(table, phase):
    """48-tick cycle of 8 poses starting at phase (pose held 6 ticks)."""
    loop = np.array([table[(phase + i//6) % 8] for i in range(48)])
    return np.zeros((0,22)), loop

def player_cycle_orig(table):
    """matches 365b: startPose = start_pose_for(eye), loop uses table[(startPose+i//6)%8]."""
    def f(eye):
        return player_cycle_fixed_phase(table, simulate.start_pose_for(eye))
    return f

def hand_model(hand='hand-1', thick=False):
    import robustness
    robust = json.loads((ROOT/'data/robustness.json').read_text())
    F = {h['id']: [f['factor'] for f in h['factors']] for h in robust['hands']}
    F['nominal'] = [1.0]*22
    m, fr = robustness.make_hand(str(ROOT/'runtime/scene.npz'), thick, F[hand])
    return m, fr

if __name__ == '__main__':
    import time
    m, fr = hand_model('hand-1')
    d = mujoco.MjData(m)
    # verify baseline matches simulate.run_drop
    for seed in [845230, 845301, 845233]:
        t=time.time(); r1 = run_targets(m, d, fr, player_cycle_orig(ORIG_TABLE), seed)
        t1=time.time()-t
        r2 = simulate.run_drop(m, d, fr, str(ROOT/'runtime/policies/365b.py'), seed, record=False, stop_on_hit=True)
        print(seed, 'fast', r1['passed'], r1['turns'], r1['hitTime'], r1['touchTime'], '%.3fs'%t1, '| sim', r2['passed'], r2['turns'], r2['hitTime'], r2['touchTime'], 'match', r1['passed']==r2['passed'] and abs(r1['turns']-r2['turns'])<1e-9)

def base_phase(eye):
    return ((eye[3]+1j*eye[4])**1e-6).imag*-15278875 - 139.94*eye[2] + 18.299

def player_orig_exact(P):
    P = np.asarray(P, float)
    def f(eye):
        base = base_phase(eye)
        loop = np.array([P[int(((base+i)%48)/6)] for i in range(48)])
        return np.zeros((0,22)), loop
    return f
