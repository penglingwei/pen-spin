#!/usr/bin/env python3
"""Prototype feedback / multi-loop lab for pen-spin policies (relaxation 1+2).

Adds two relaxations on top of the open-loop 8-pose scripts:
  * multi-loop / segmented programs (several precomputed loops per cell,
    switched at fixed times or by feedback);
  * a small state observation during rollout (pen center z, axis tilt, angular
    speed, touched flag) to drive loop/phase switching.

Observation is only the pen's world pose (as a noisy vision tracker would give);
no hand-joint state is used.  All loops still come from tuneable params
(G.params_from_script).  Evaluation mirrors simulate.run_drop's 50 Hz control,
5 ms physics, pass rule (touched, no floor contact, >=10 turns), and stops on
the first floor contact for failing seeds.
"""
import sys
from pathlib import Path

import numpy as np
import mujoco

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import generate_hand_policies as G
import simulate


def loop_from_tables(tables, params, eye):
    """Return the 8*hold loop for one seed given precomputed tables."""
    b, sub, r = G._bucket_sub(eye)
    off = int(params['phase'][sub])
    fp = params.get('fine_phase')
    if fp:
        fi = G._fine_index(eye, sub)
        off = fp.get(fi, fp.get(str(fi), off))
    hold = int(params.get('hold', 6))
    bh = params.get('bucket_hold')
    poses = tables[sub]
    if bh:
        h = int(bh[b])
        return np.array([poses[int((off + r + i) / h) % 8] for i in range(8 * h)], dtype=float)
    holds = [int(x) for x in (params.get('holds') or [hold] * 8)]
    if all(x == hold for x in holds):
        return np.array([poses[int((off + r + i) / hold) % 8] for i in range(8 * hold)], dtype=float)
    cycle = [k for k, h in enumerate(holds) for _ in range(h)]
    total = len(cycle)
    start = int(off + r) % total
    order = cycle[start:] + cycle[:start]
    return np.array([poses[k] for k in order], dtype=float)


class Controller:
    """Loop program with optional feedback-driven switching."""

    def __init__(self, loops, spec):
        self.loops = [np.asarray(l, dtype=float) for l in loops]
        self.spec = spec
        self.mode = spec.get('mode', 'segmented')
        self.idx = 0
        self.seg_start = 0
        self.next_allowed = -10**9
        self.decided = False
        self.targets = spec.get('targets') or [{'loop': 0, 'rot': 0}]
        self.rot = int(self.targets[0].get('rot', 0))
        self.loop_i = int(self.targets[0].get('loop', 0))
        self.segments = spec.get('segments')
        if self.mode == 'segmented' and not self.segments:
            self.segments = [{'start': 0, 'loop': 0, 'rot': 0}]
        self.fb_period = int(spec.get('fb_period', 5))
        self.fb_delay = int(spec.get('fb_delay', 5))
        self.dwell = int(spec.get('dwell', 10))
        self.th = spec.get('th', {})
        self.require_touched = bool(spec.get('require_touched', True))
        self.phase_shift = 0
        self.delta = int(spec.get('delta', 4))
        self.max_shift = int(spec.get('max_shift', 48))

    def _apply_target(self, tgt, tick):
        self.loop_i = int(tgt.get('loop', 0))
        self.rot = int(tgt.get('rot', 0))
        self.seg_start = tick

    def act(self, tick, obs):
        if self.mode == 'segmented':
            seg = self.segments[0]
            for s in self.segments:
                if tick >= s['start']:
                    seg = s
                else:
                    break
            loop = self.loops[int(seg.get('loop', 0))]
            pos = (tick - int(seg['start']) + int(seg.get('rot', 0))) % len(loop)
            return loop[pos]
        if self.mode == 'nudge':
            if (obs is not None and tick >= self.fb_delay and tick >= self.next_allowed
                    and (obs.get('touched') or not self.require_touched)):
                th = self.th
                risk = False
                after = int(self.spec.get('after', 0))
                if tick >= after:
                    if 'tilt' in th and obs['tilt'] > th['tilt']:
                        risk = True
                    if 'z' in th and obs['z'] < th['z']:
                        risk = True
                    if 'omega' in th and obs['omega'] < th['omega']:
                        risk = True
                    if 'omega_hi' in th and obs['omega'] > th['omega_hi']:
                        risk = True
                if risk and abs(self.phase_shift) < self.max_shift:
                    self.phase_shift += self.delta
                    self.next_allowed = tick + self.dwell
            loop = self.loops[self.loop_i]
            pos = (tick + self.phase_shift + self.rot) % len(loop)
            return loop[pos]
        if self.mode in ('risk_switch', 'phase_try'):
            if (obs is not None and tick >= self.fb_delay and tick >= self.next_allowed
                    and (obs.get('touched') or not self.require_touched)):
                th = self.th
                risk = False
                after = int(self.spec.get('after', 0))
                if tick >= after:
                    if 'tilt' in th and obs['tilt'] > th['tilt']:
                        risk = True
                    if 'z' in th and obs['z'] < th['z']:
                        risk = True
                    if 'omega' in th and obs['omega'] < th['omega']:
                        risk = True
                    if 'omega_hi' in th and obs['omega'] > th['omega_hi']:
                        risk = True
                if risk:
                    self.idx = (self.idx + 1) % len(self.targets)
                    self._apply_target(self.targets[self.idx], tick)
                    self.next_allowed = tick + self.dwell
            loop = self.loops[self.loop_i]
            pos = (tick - self.seg_start + self.rot) % len(loop)
            return loop[pos]
        loop = self.loops[self.loop_i]
        return loop[tick % len(loop)]


def _rollout(m, d, friction, seed, loops, spec):
    static, dynamic, speed = friction
    diff = static - dynamic
    m.dof_frictionloss[:22] = static
    eye = simulate.drop(m, d, seed)
    record_init = bool(spec.get('record_init'))
    init_info = None
    if record_init:
        q0 = d.qpos[22:].copy()
        palm = d.xmat[1].reshape(3, 3)
        true_pos = (q0[:3] - d.xpos[1]) @ palm
        true_dir = simulate.axis(q0[3:].reshape(1, 4))[0] @ palm
        true_eye = np.concatenate([np.tanh(true_pos * 4) * 0.25, true_dir])
        init_info = {
            'eye': [float(v) for v in eye],
            'true_eye': [float(v) for v in true_eye],
            'true_pos_world': [float(v) for v in q0[:3]],
            'true_dir_world': [float(v) for v in simulate.axis(q0[3:].reshape(1, 4))[0]],
        }
    ctrl = Controller(loops, spec)
    (pen,) = np.flatnonzero(m.geom_bodyid == m.nbody - 1)
    r, half = m.geom_size[pen, :2]
    touched = False
    touch_step = None
    substeps = round(1 / (simulate.CONTROL_HZ * m.opt.timestep))
    warning = False
    hit_step = None
    step = 0
    line_prev = None
    cross_sum = 0.0
    theta_prev = None
    t_prev = None
    omega = 0.0
    obs = None
    fb_period = int(spec.get('fb_period', 5))
    fb_delay = int(spec.get('fb_delay', 5))
    log_states = bool(spec.get('log_states'))
    state_log = []
    for tick in range(simulate.TICKS):
        if tick >= fb_delay and (tick - fb_delay) % fb_period == 0:
            q = d.qpos[22:]
            u = simulate.axis(q[3:].reshape(1, 4))[0]
            theta = float(np.arctan2(u[1], u[0]))
            if touched:
                t = tick * 0.02
                if theta_prev is None:
                    theta_prev = theta
                    t_prev = t
                    omega = 0.0
                else:
                    dt = max(1e-6, t - t_prev)
                    dth = (theta - theta_prev + np.pi) % (2 * np.pi) - np.pi
                    omega = dth / dt
                    theta_prev = theta
                    t_prev = t
            obs = {'z': float(q[2]), 'tilt': float(abs(u[2])), 'omega': float(omega),
                   'touched': bool(touched), 'tick': tick, 'theta': theta}
            if log_states:
                state_log.append(dict(obs))
        d.ctrl[::2] = ctrl.act(tick, obs)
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
            q = d.qpos[22:]
            u = simulate.axis(q[3:].reshape(1, 4))[0]
            az = abs(float(u[2]))
            bottom = q[2] - r * np.sqrt(max(0.0, 1 - az * az)) - half * az
            if bottom <= 0:
                hit_step = step
                break
            line = float(u[0]) + 1j * float(u[1])
            if line_prev is not None:
                cross_sum += float((line_prev.conjugate() * line).imag)
            line_prev = line
        if warning or hit_step is not None:
            break
    turns = abs(cross_sum) / (2 * np.pi)
    passed = bool(touched and hit_step is None and turns >= 10 and not warning)
    row = (int(seed), passed, round(float(turns), 4), bool(touched),
           None if touch_step is None else round(touch_step * 0.005, 3),
           None if hit_step is None else round(hit_step * 0.005, 3),
           simulate.start_pose_for(eye), bool(warning))
    if record_init:
        return row + ({'log': state_log if log_states else None, 'init': init_info},)
    return row + ((state_log,) if log_states else ())


def json_key(p):
    import json
    return json.dumps(p, sort_keys=True)


def _fb_task(item):
    cid, spec, seeds = item
    m, d, friction, P = G._W
    tables = {}
    for lp in spec['loops']:
        key = json_key(lp['params'])
        if key not in tables:
            tables[key] = G.build_tables(P, lp['params'])
    rows = []
    for seed in seeds:
        eye = simulate.drop(m, d, seed)
        loops = [loop_from_tables(tables[json_key(lp['params'])], lp['params'], eye) for lp in spec['loops']]
        rows.append(_rollout(m, d, friction, seed, loops, spec))
    return cid, rows


class FBPool:
    def __init__(self, config, hand, factors, workers=10):
        self.config = config
        self.hand = hand
        self.factors = factors
        self.workers = workers
        self.pool = None

    def __enter__(self):
        import multiprocessing as mp
        spec = G.CFG_SPECS[self.config]
        self.pool = mp.get_context('spawn').Pool(
            self.workers, initializer=G._init_worker,
            initargs=(self.hand, spec['thick'], spec['base_script'], self.factors, None),
        )
        return self

    def __exit__(self, *exc):
        if self.pool is not None:
            self.pool.close()
            self.pool.join()

    def eval_pairs(self, pairs, chunk=2):
        tasks = []
        for i, (spec, seeds) in enumerate(pairs):
            seeds = list(seeds)
            for j in range(0, len(seeds), chunk):
                tasks.append((i, spec, seeds[j:j + chunk]))
        acc = {}
        for cid, rr in self.pool.imap_unordered(_fb_task, tasks):
            acc.setdefault(cid, []).extend(rr)
        return [sorted(acc[i], key=lambda r: r[0]) for i in range(len(pairs))]

    def eval(self, specs, seeds):
        return self.eval_pairs([(s, seeds) for s in specs])
