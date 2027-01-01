#!/usr/bin/env python3
"""Headless pen-spin simulator for the `pen-spin` DSH sidebar plugin.

Derived from `unitree/eval.py` in Trinkle23897/beating-neural-nets (same drop
distribution, friction model, 50 Hz control loop, 60 s window and pass
criterion), with two additions:

* trajectory mode records the pen + hand skeleton at 25 fps (every 8 physics
  steps) plus the running effective-turn / floor-clearance series, so the
  sidebar can replay a drop in 3D;
* summary mode runs a seed range for every configured policy and emits the
  per-seed outcome table (pass, effective turns, touched, first floor hit).

Only the standard library, NumPy and MuJoCo are used.  Run with the runtime
venv:  .runtime/venv/bin/python runtime/simulate.py <command> ...
"""

import argparse
import base64
import json
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
CONTROL_HZ = 50
TICKS = 60 * CONTROL_HZ
FRAME_STEP = 8  # physics steps per recorded frame: 8 * 5 ms = 40 ms -> 25 fps
FPS = 1.0 / (FRAME_STEP * 0.005)
# Finger bodies (body 1 = palm, body 24 = pen): index 2-5, little 6-10,
# middle 11-14, ring 15-18, thumb 19-23.  Order matches
# data/robustness.json's `hands[].factors` (22 entries) and runtime/robustness.py.
FINGER_BODIES = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]


def apply_hand_factors(m, factors):
    """Scale the 22 finger link offsets (body_pos) for a random-hand replay.

    Same operation as runtime/robustness.py: palm, joint axes/limits, mesh
    shapes and masses are untouched; only joint-to-joint lengths change.
    """
    if not factors:
        return m
    if len(factors) != len(FINGER_BODIES):
        raise ValueError(f"hand factors must have {len(FINGER_BODIES)} values, got {len(factors)}")
    for body, factor in zip(FINGER_BODIES, factors):
        m.body_pos[body] = m.body_pos[body] * float(factor)
    return m


def axis(quat):
    """World direction of the pen's long axis (same formula as unitree/eval.py)."""
    w, x, y, z = quat.T
    return np.stack(
        (1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)), -1
    )


def drop(m, d, seed):
    """Initial state + one noisy camera reading; verbatim from unitree/eval.py."""
    rng = np.random.default_rng(seed)
    mujoco.mj_resetData(m, d)
    d.qpos[:22] = 0
    d.qpos[22:25] = rng.uniform([-0.115, -0.015, 0.35], [-0.085, 0.015, 0.65])
    yaw, pitch = rng.uniform([-180.0, -10.0], [180.0, 10.0])
    a, b = np.deg2rad([yaw, -pitch]) * 0.5
    u, v, x, z = np.cos(a), np.sin(a), np.cos(b), np.sin(b)
    d.qpos[25:] = u * x, -v * z, u * z, v * x
    mujoco.mj_forward(m, d)

    def wobble(limit):
        q, rot = np.empty(4), np.empty(9)
        vec = rng.normal(size=3)
        mujoco.mju_axisAngle2Quat(
            q, vec / np.linalg.norm(vec), rng.uniform(-limit, limit)
        )
        mujoco.mju_quat2Mat(rot, q)
        return rot.reshape(3, 3)

    palm = d.xmat[1].reshape(3, 3)
    shift = rng.uniform(-0.008, 0.008, 3)
    bias = wobble(0.05)
    pos = (d.qpos[22:25] - d.xpos[1]) @ palm + shift + rng.uniform(-0.002, 0.002, 3)
    direction = wobble(0.015) @ bias @ (axis(d.qpos[25:]) @ palm)
    return [*(np.tanh(pos * 4) * 0.25), *direction]


def load_scene(scene_path, thick):
    with np.load(scene_path) as scene:
        model = scene["mjb_thick" if thick else "mjb"]
        m = mujoco.MjModel.from_binary_path("hand.mjb", {"hand.mjb": model.tobytes()})
        # Keep the stored dtypes: float32 `static`/`dynamic` are what
        # unitree/eval.py feeds into the friction model, and rounding the
        # difference in float64 changes contact trajectories noticeably.
        friction = (scene["static"], scene["dynamic"], scene["speed"].item())
    return m, friction


def load_policy(policy_path):
    from runpy import run_path

    return run_path(str(policy_path))["play"]


def start_pose_for(eye):
    """The index 0..7 the delivered script picks from its height/orientation read."""
    value = (
        ((eye[3] + 1j * eye[4]) ** 1e-6).imag * -15278875 - 139.94 * eye[2] + 18.299
    )
    return int(value % 48 / 6)


def decode_poses(source):
    """Decode the 176-char pose table of a 365 B policy into 8 x 22 radians.

    Returns [] when the source does not use the known `for c in '...'` table.
    """
    try:
        table = source.split("for c in'")[1].split("'[int")[0]
    except IndexError:
        return []
    values = [((ord(c) + 26) % 226 - 127) * 0.014 for c in table]
    if len(values) != 176:
        return []
    return [values[i * 22 : (i + 1) * 22] for i in range(8)]


def run_drop(m, d, friction, player, seed, record=False, stop_on_hit=False):
    """Run one 60 s drop; mirrors unitree/eval.py and adds metrics/recording.

    With stop_on_hit=True the loop stops at the first floor contact.  That is
    exact for passed / turns / hitTime / touched (the pass rule is False once
    any contact exists and turns freeze at the first contact) and makes failing
    drops much cheaper; trajectory replay keeps the default full run.
    """
    static, dynamic, speed = friction
    diff = static - dynamic
    m.dof_frictionloss[:22] = static
    eye = drop(m, d, seed)
    intro, loop = load_policy(player)(eye)
    targets = np.array([*intro, *loop], dtype=float)
    if (
        not len(loop)
        or targets.shape != (len(intro) + len(loop), 22)
        or not np.isfinite(targets).all()
    ):
        raise ValueError(
            "play(eye) must return an intro and a nonempty loop of 22 finite angles per tick"
        )

    (pen,) = np.flatnonzero(m.geom_bodyid == m.nbody - 1)
    r, half = m.geom_size[pen, :2]
    hand_ids = np.arange(1, m.nbody - 1)
    touched = False
    touch_step = None
    substeps = round(1 / (CONTROL_HZ * m.opt.timestep))
    trajectory = np.empty((TICKS * substeps + 1, 7))
    trajectory[0] = d.qpos[22:]
    frames = []
    if record:
        frames.append(
            np.concatenate((d.xpos[hand_ids].reshape(-1), d.qpos[22:29])).astype("<f4")
        )
    warning = False
    hit_early = False
    step = 0
    started = time.monotonic()
    for tick in range(TICKS):
        i = tick if tick < len(intro) else len(intro) + (tick - len(intro)) % len(loop)
        d.ctrl[::2] = targets[i]
        for _ in range(substeps):
            m.dof_frictionloss[:22] = dynamic + diff * np.exp(
                -((d.qvel[:22] / speed) ** 2)
            )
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
            trajectory[step] = d.qpos[22:]
            if record and step % FRAME_STEP == 0:
                frames.append(
                    np.concatenate((d.xpos[hand_ids].reshape(-1), d.qpos[22:29])).astype(
                        "<f4"
                    )
                )
            if stop_on_hit:
                q = d.qpos[22:]
                w, qx, qy, qz = q[3], q[4], q[5], q[6]
                az = abs(2 * (qx * qz - w * qy))
                if q[2] - r * np.sqrt(max(0.0, 1 - az * az)) - half * az <= 0:
                    hit_early = True
                    break
        if warning or hit_early:
            break
    elapsed = time.monotonic() - started

    meta = {
        "seed": int(seed),
        "touched": bool(touched),
        "touchTime": None if touch_step is None else round(touch_step * 0.005, 3),
        "hitTime": None,
        "hitCount": 0,
        "endTime": round(step * 0.005, 3),
        "warning": bool(warning),
        "startPose": start_pose_for(eye),
        "eye": [round(float(v), 6) for v in eye],
        "penRadius": float(r),
        "penHalfLength": float(half),
        "simSeconds": round(elapsed, 3),
    }
    def pack_frames():
        meta["framesBase64"] = base64.b64encode(np.stack(frames).tobytes()).decode(
            "ascii"
        )
        meta["frameCount"] = len(frames)
        meta["frameStrideFloats"] = 3 * len(hand_ids) + 7
        meta["handBodyCount"] = len(hand_ids)
        meta["frameDt"] = round(FRAME_STEP * 0.005, 3)

    if warning:
        meta.update(passed=False, turns=0.0, reason="solver-warning")
        if record:
            pack_frames()
        return meta

    traj = trajectory[: step + 1]
    if not np.isfinite(traj).all():
        meta.update(passed=False, turns=0.0, reason="non-finite")
        if record:
            pack_frames()
        return meta

    x, y, z = axis(traj[:, 3:]).T
    bottom = traj[:, 2] - r * np.sqrt(np.maximum(0, 1 - z * z)) - half * abs(z)
    hits = np.flatnonzero(bottom <= 0)
    end = int(hits[0]) if len(hits) else len(traj)
    line = x[:end] + 1j * y[:end]
    cross = np.zeros(len(traj), dtype=float)
    if len(line) > 1:
        cross[1:end] = (line[:-1].conj() * line[1:]).imag
    cumulative = np.abs(np.cumsum(cross)) / (2 * np.pi)
    turns = float(cumulative[-1])
    if len(hits):
        meta["hitTime"] = round(int(hits[0]) * 0.005, 3)
        meta["floorContactSteps"] = int(len(hits))
    meta.update(
        passed=bool(touched and not len(hits) and turns >= 10),
        turns=round(turns, 4),
        turnsExact=turns,
        reason="ok",
    )
    if record:
        # Frame k (0-based) is the state after k * FRAME_STEP physics steps,
        # i.e. at k * 0.04 s.  The loop records every multiple of FRAME_STEP,
        # so sampled steps are exactly range(0, len(frames) * FRAME_STEP, FRAME_STEP).
        pack_frames()
        sampled = [k * FRAME_STEP for k in range(len(frames))]
        meta["turnSeries"] = [round(float(cumulative[s]), 4) for s in sampled]
        meta["bottomSeries"] = [round(float(bottom[s]), 4) for s in sampled]
    return meta


def short_body_names(m):
    names = []
    for i in range(1, m.nbody):
        name = m.body(i).name
        if "robot_Links_" in name:
            name = name.split("robot_Links_", 1)[1]
        elif "object_" in name:
            name = name.split("object_", 1)[1]
        name = name.replace("_link", "")
        if name.endswith("Geometry_pen") or name == "pen":
            name = "pen"
        names.append(name)
    parents = [int(m.body_parentid[i]) for i in range(1, m.nbody)]
    return names, parents


def scene_info(m, thick):
    names, parents = short_body_names(m)
    return {
        "bodyNames": names,
        "bodyParents": parents,
        "handBodyCount": len(names) - 1,
        "floorZ": 0.0,
        "controlHz": CONTROL_HZ,
        "fps": FPS,
        "frameStep": FRAME_STEP,
        "thick": bool(thick),
    }


def resolve_hand_policy(policy_path, policy_id="", hand_id=""):
    """Use a hand-specific policy script when the row defines one.

    `data/policies.json` can map a hand (e.g. hand-1) to an adapted script
    (e.g. 365b-hand1.py) for a policy row.  This is applied here as well as in
    the Host so old and new callers agree: an old caller that passes the row's
    default `--policy .../365b.py --policy-id base --hand-id hand-1` still gets
    the hand-1-adapted script.
    """
    if not hand_id or hand_id == "nominal":
        return Path(policy_path)
    try:
        config = json.loads((HERE.parent / "data" / "policies.json").read_text())
    except Exception:
        return Path(policy_path)
    entries = [e for e in config if isinstance(e, dict)]
    entry = None
    if policy_id:
        entry = next((e for e in entries if e.get("id") == policy_id), None)
    if entry is None:
        stem = Path(policy_path).name
        entry = next((e for e in entries if e.get("script") == stem), None)
    if not entry:
        return Path(policy_path)
    override = (entry.get("handScripts") or {}).get(hand_id)
    if not override:
        return Path(policy_path)
    return HERE / "policies" / override


def do_trajectory(args):
    m, friction = load_scene(args.scene, args.thick)
    factors = None
    if getattr(args, "hand_factors", ""):
        factors = json.loads(args.hand_factors)
        if not isinstance(factors, list) or len(factors) != len(FINGER_BODIES):
            raise SystemExit(f"--hand-factors must be a JSON array of {len(FINGER_BODIES)} numbers")
        apply_hand_factors(m, factors)
    hand_id = getattr(args, "hand_id", "") or ("random" if factors else "nominal")
    policy_path = resolve_hand_policy(args.policy, args.policy_id or "", hand_id)
    d = mujoco.MjData(m)
    meta = run_drop(m, d, friction, policy_path, args.seed, record=True)
    out = dict(meta)
    out["policy"] = args.policy_id or Path(args.policy).stem
    out["policyScript"] = policy_path.name
    out["thick"] = bool(args.thick)
    out["hand"] = hand_id
    out["handFactors"] = factors
    names, parents = short_body_names(m)
    out["bodyNames"] = names
    out["bodyParents"] = parents
    out["fps"] = FPS
    out["frameStep"] = FRAME_STEP
    if args.out:
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
    else:
        sys.stdout.write(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
    return out


def _summary_task(task):
    policy_path, scene_path, thick, seed = task
    m, friction = load_scene(scene_path, thick)
    d = mujoco.MjData(m)
    meta = run_drop(m, d, friction, policy_path, seed, record=False)
    return seed, {
        "seed": int(seed),
        "passed": bool(meta["passed"]),
        "turns": round(float(meta["turns"]), 4),
        "touched": bool(meta["touched"]),
        "touchTime": meta["touchTime"],
        "hitTime": meta["hitTime"],
        "endTime": meta["endTime"],
        "warning": bool(meta["warning"]),
        "startPose": meta["startPose"],
        "reason": meta.get("reason", "ok"),
    }


def do_summary(args):
    from multiprocessing import Pool

    config = json.loads(Path(args.config).read_text())
    scene = Path(args.scene)
    seeds = list(range(args.seed_start, args.seed_start + args.seed_count))
    policies = []
    if args.only:
        wanted = set(args.only.split(","))
        config = [p for p in config if p["id"] in wanted]
    # First pass: collect scene metadata from one base model.
    m, friction = load_scene(scene, False)
    info = scene_info(m, False)
    m_thick, friction_thick = load_scene(scene, True)
    info_thick = scene_info(m_thick, True)
    scene_meta = {
        "name": "unitree Dex5-S pen spin (free spin)",
        "base": info,
        "thick": info_thick,
        "pen": {
            "lengthMm": 230,
            "massG": 35,
            "baseDiameterMm": 16,
            "thickDiameterMm": 17.6,
        },
        "seeds": {"start": args.seed_start, "count": args.seed_count},
    }
    for entry in config:
        policy_path = HERE / "policies" / entry["script"]
        source = policy_path.read_text(encoding="utf-8")
        tasks = [
            (str(policy_path), str(scene), bool(entry.get("thick")), seed)
            for seed in seeds
        ]
        started = time.monotonic()
        results = []
        if args.workers > 1 and len(tasks) > 1:
            with Pool(processes=args.workers) as pool:
                for seed, row in pool.imap_unordered(_summary_task, tasks, chunksize=2):
                    results.append(row)
        else:
            results = [_summary_task(t)[1] for t in tasks]
        results.sort(key=lambda r: r["seed"])
        elapsed = time.monotonic() - started
        passed = sum(1 for r in results if r["passed"])
        policies.append(
            {
                "id": entry["id"],
                "shortLabel": entry["shortLabel"],
                "policyLabel": entry.get("policyLabel", entry["shortLabel"]),
                "penLabel": entry.get("penLabel", ""),
                "script": entry["script"],
                "handScripts": entry.get("handScripts", {}),
                "thick": bool(entry.get("thick")),
                "penDiameterMm": entry.get("penDiameterMm"),
                "bytes": len(source.encode("utf-8")),
                "source": source,
                "poses": decode_poses(source),
                "passed": passed,
                "total": len(results),
                "rate": round(passed / len(results), 4) if results else 0.0,
                "meanTurns": round(
                    sum(r["turns"] for r in results) / len(results), 3
                )
                if results
                else 0.0,
                "meanTurnsPassed": round(
                    sum(r["turns"] for r in results if r["passed"])
                    / max(1, passed),
                    3,
                ),
                "touchedCount": sum(1 for r in results if r["touched"]),
                "hitCount": sum(1 for r in results if r["hitTime"] is not None),
                "solveSeconds": round(elapsed, 2),
                "results": results,
            }
        )
        print(
            f"{entry['id']}: {passed}/{len(results)} ({passed / len(results):.1%}) in {elapsed:.1f}s",
            file=sys.stderr,
            flush=True,
        )
    summary = {
        "ok": True,
        "generatedAt": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "engine": {
            "mujoco": mujoco.__version__,
            "numpy": np.__version__,
            "python": sys.version.split()[0],
            "source": "runtime/simulate.py (same drop, friction, 50 Hz control and pass criterion as unitree/eval.py)",
            "turnsFormula": "|sum imag(conj(u_t) * u_{t+1})| / 2pi every 5 ms, frozen at first floor contact",
            "passRule": "hand touches pen, no floor contact in 60 s, effective turns >= 10; solver warnings fail",
        },
        "scene": scene_meta,
        "policies": policies,
    }
    text = json.dumps(summary, ensure_ascii=False, separators=(",", ":"))
    if args.out:
        Path(args.out).write_text(text)
    else:
        sys.stdout.write(text)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    t = sub.add_parser("trajectory", help="simulate one drop and emit frames")
    t.add_argument("--scene", type=Path, default=HERE / "scene.npz")
    t.add_argument("--policy", type=Path, required=True)
    t.add_argument("--policy-id", default="")
    t.add_argument("--thick", action="store_true")
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--out", type=Path, default=None)
    t.add_argument("--hand-factors", default="", help="JSON array of 22 finger-link scale factors (random-hand replay)")
    t.add_argument("--hand-id", default="", help="hand id recorded in the output meta, e.g. hand-1")

    s = sub.add_parser("summary", help="run every policy over a seed range")
    s.add_argument("--scene", type=Path, default=HERE / "scene.npz")
    s.add_argument("--config", type=Path, default=HERE.parent / "data" / "policies.json")
    s.add_argument("--seed-start", type=int, default=845230)
    s.add_argument("--seed-count", type=int, default=128)
    s.add_argument("--workers", type=int, default=8)
    s.add_argument("--only", default="")
    s.add_argument("--out", type=Path, default=None)

    args = parser.parse_args()
    if args.command == "trajectory":
        do_trajectory(args)
    elif args.command == "summary":
        do_summary(args)


if __name__ == "__main__":
    main()
