import sys, json, time, math
import numpy as np
sys.path.insert(0,'/tmp/penopt')
import harness

BASE = json.load(open('/tmp/penopt/base20.json'))
SCALES = {int(k):v for k,v in BASE['scales'].items()}
P = harness.orig_P()
C0 = harness.init_C(P)
CBASE = C0 * np.array([SCALES[b] for b in range(8)])[:,None,None]
BUCKET_SEEDS = {}
for r in BASE['rows']:
    BUCKET_SEEDS.setdefault(r[6],[]).append(r[0])
for b in BUCKET_SEEDS: BUCKET_SEEDS[b].sort()

def score_rows(rows):
    s=0.0
    for r in rows:
        seed,passed,turns,touched,touchTime,hitTime,startPose,warning = r
        if passed:
            s += 100.0
        elif warning or not touched:
            s += 0.0
        else:
            s += min(turns,10.0) + 5.0*min(hitTime if hitTime is not None else 60.0, 60.0)/60.0
    return s

def summarize(rows):
    passed=sum(r[1] for r in rows)
    return dict(passed=passed, score=round(score_rows(rows),2), turns=round(sum(r[2] for r in rows),1),
                maxHit=round(max((r[5] if r[5] is not None else 60.0) for r in rows),1))

def mutate_struct(base, rng, sigma):
    """per-joint scaling perturbation (22) + per-pose offset? returns new C_b"""
    jscale = 1.0 + rng.normal(0, sigma, 22)
    return base * jscale[None,:]

def mutate_full(base, rng, sigma):
    return base + rng.normal(0, sigma, base.shape)

def mutate_scale(base, rng, sigma):
    """per-pose scale + per-joint scale"""
    pscale = 1.0 + rng.normal(0, sigma, 8)
    jscale = 1.0 + rng.normal(0, sigma, 22)
    return base * pscale[:,None] * jscale[None,:]
