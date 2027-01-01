import math, sys
import numpy as np
import mujoco
sys.path.insert(0, '/tmp/penopt')
import simulate

TICKS = simulate.TICKS

def run_fast(m, d, friction, get_targets, seed, max_time=None):
    static, dynamic, speed = friction
    diff = static - dynamic
    m.dof_frictionloss[:22] = static
    eye = simulate.drop(m, d, seed)
    intro, loop = get_targets(eye)
    intro = np.asarray(intro, dtype=float) if len(intro) else None
    loop = np.asarray(loop, dtype=float)
    nintro = 0 if intro is None else len(intro)
    nloop = len(loop)
    (pen,) = np.flatnonzero(m.geom_bodyid == m.nbody - 1)
    r, half = m.geom_size[pen, :2]
    r = float(r); half = float(half)
    nticks = TICKS if max_time is None else min(TICKS, int(max_time * simulate.CONTROL_HZ))
    bodyid = m.geom_bodyid
    is_hand_geom = bodyid != 0
    touched = False
    touch_step = None
    step = 0
    warning = False
    hit_step = None
    prevx = 0.0; prevy = 0.0
    have_prev = False
    total_cross = 0.0
    for tick in range(nticks):
        if intro is not None and tick < nintro:
            d.ctrl[::2] = intro[tick]
        else:
            d.ctrl[::2] = loop[(tick - nintro) % nloop]
        for _ in range(4):
            m.dof_frictionloss[:22] = dynamic + diff * np.exp(-((d.qvel[:22] / speed) ** 2))
            mujoco.mj_step(m, d)
            step += 1
            if d.warning.number.any():
                warning = True
                break
            if not touched and d.ncon:
                c = d.contact
                if (is_hand_geom[c.geom].all(axis=1) & (c.geom == pen).any(axis=1) & (c.dist <= 0)).any():
                    touched = True
                    touch_step = step
            q = d.qpos
            w = q[25]; xq = q[26]; yq = q[27]; zq = q[28]
            ax = 1.0 - 2.0 * (yq*yq + zq*zq)
            ay = 2.0 * (xq*yq + w*zq)
            az = 2.0 * (xq*zq - w*yq)
            pz = q[24]
            if pz - r * math.sqrt(max(0.0, 1.0 - az*az)) - half * abs(az) <= 0.0:
                hit_step = step
                break
            if have_prev:
                total_cross += prevx * ay - prevy * ax
            prevx = ax; prevy = ay; have_prev = True
        if warning or hit_step is not None:
            break
    if warning:
        return dict(passed=False, turns=0.0, touched=bool(touched), touchTime=None if touch_step is None else round(touch_step*0.005,3), hitTime=None, startPose=simulate.start_pose_for(eye), eye=eye, warning=True, reason='solver-warning')
    turns = abs(total_cross) / (2 * math.pi)
    hitTime = round(hit_step * 0.005, 3) if hit_step is not None else None
    truncated = (max_time is not None and nticks < TICKS and hit_step is None)
    passed = bool(touched and hit_step is None and turns >= 10.0 and not truncated)
    return dict(passed=passed, turns=round(turns, 4), touched=bool(touched), touchTime=None if touch_step is None else round(touch_step*0.005,3), hitTime=hitTime, startPose=simulate.start_pose_for(eye), eye=eye, warning=False, reason='truncated' if truncated else 'ok')
