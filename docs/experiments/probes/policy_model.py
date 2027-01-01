import sys
from pathlib import Path
import numpy as np
ROOT = Path('/Users/penglingwei/Documents/heuristic-learning/pen-spin')
sys.path.insert(0, '/tmp/penopt')
import harness

FINGERS = {'index':[0,1,2,3],'little':[4,5,6,7,8],'middle':[9,10,11,12],'ring':[13,14,15,16],'thumb':[17,18,19,20,21]}
FINGER_ORDER = ['index','little','middle','ring','thumb']
FINGER_OF_JOINT = [0,0,0,0, 1,1,1,1,1, 2,2,2,2, 3,3,3,3, 4,4,4,4,4]
DEFAULT_SCALES = [0.965, 0.975, 0.975, 0.96, 0.955, 0.95, 0.965, 0.96]
BASE_P = harness.orig_P()

def initial_params():
    return {
        'scales': list(DEFAULT_SCALES),
        'gain': {'index':1.0,'little':1.0,'middle':1.0,'ring':1.0,'thumb':1.0},
        'bucket_gain': [[1.0]*5 for _ in range(8)],
        'sub_gain': [[1.0]*5 for _ in range(64)],
        'sub_scale': [1.0]*64,
    }

def ensure_sub_defaults(params):
    if 'sub_gain' not in params or len(params['sub_gain']) != 64:
        params['sub_gain'] = [[1.0]*5 for _ in range(64)]
    if 'sub_scale' not in params or len(params['sub_scale']) != 64:
        params['sub_scale'] = [1.0]*64
    return params

def gain22(params):
    g = params['gain']
    return [g[FINGER_ORDER[FINGER_OF_JOINT[j]]] for j in range(22)]

def table_for_bucket(params, b):
    """Bucket-level 8x22 table (sub trims ignored)."""
    gg = gain22(params); bg = params['bucket_gain'][b]; ks = params['scales'][b]
    rows = []
    for k in range(8):
        row = []
        for j in range(22):
            f = FINGER_OF_JOINT[j]
            row.append(((BASE_P[(b+k) % 8][j] * gg[j]) * bg[f]) * ks)
        rows.append(row)
    return np.array(rows, dtype=float)

def table_for_sub(params, sub):
    """Canonical 8x22 table for sub-bucket `sub` (0..63):
    (((((P * global_gain) * bucket_gain) * bucket_scale) * sub_gain) * sub_scale)."""
    ensure_sub_defaults(params)
    b = sub // 8
    gg = gain22(params); bg = params['bucket_gain'][b]; ks = params['scales'][b]
    sg = params['sub_gain'][sub]; ss = params['sub_scale'][sub]
    rows = []
    for k in range(8):
        row = []
        for j in range(22):
            f = FINGER_OF_JOINT[j]
            row.append(((((BASE_P[(b+k) % 8][j] * gg[j]) * bg[f]) * ks) * sg[f]) * ss)
        rows.append(row)
    return np.array(rows, dtype=float)

def full_C(params):
    return np.stack([table_for_bucket(params, b) for b in range(8)])

def make_script(params, phase=None):
    ensure_sub_defaults(params)
    tab = (ROOT/'runtime/policies/365b.py').read_text().split("for c in'")[1].split("'[int")[0]
    ks = ', '.join(repr(float(k)) for k in params['scales'])
    gg = gain22(params)
    gs = ', '.join(repr(float(x)) for x in gg)
    bg = params['bucket_gain']
    bgs = ',\n    '.join('(' + ', '.join(repr(float(x)) for x in row) + ')' for row in bg)
    sg = params['sub_gain']; ss = params['sub_scale']
    sgs = ',\n    '.join('(' + ', '.join(repr(float(x)) for x in row) + ')' for row in sg)
    sss = ', '.join(repr(float(x)) for x in ss)
    desc = ', '.join(f'{fn} x{params["gain"][fn]:.3f}' for fn in FINGER_ORDER)
    phase = list(phase) if phase is not None else [0]*64
    ph = ', '.join(str(int(x)) for x in phase)
    nz_phase = [(i, int(v)) for i, v in enumerate(phase) if int(v) != 0]
    nz_sub = [i for i in range(64) if any(abs(x-1.0) > 1e-12 for x in sg[i]) or abs(ss[i]-1.0) > 1e-12]
    return f'''"""Hand-1-adapted open-loop policy for the original 16 mm pen.

Random hand #1 (hand-1) reshapes the Dex5-S finger links, so the stock 365b.py
gesture table over-flexes that hand and the pen leaves its orbit after a few
seconds (1/128 passes).  This script keeps the same 8-gesture cycle, the same
176 pose constants and the same release-reading phase rule as 365b.py, and
applies calibrated amplitude/phase corrections found by black-box self-scoring
on the CPU MuJoCo simulator (same drop / control / pass rule as 365b.py):

  * per-start-bucket amplitude k_b;
  * per-finger gain (ring / thumb / middle reach and contact timing);
  * per-bucket finger trim on top of the global gains;
  * per-sub-bucket trim (64 sub-buckets = 8 start buckets x e[3] sign x
    height quartile) and a 64-entry start-phase tick offset table.

Global finger gains: {desc}.
Per-bucket scales: ({ks}).
Non-zero start-phase tick offsets (sub-bucket: ticks): {nz_phase}.
Sub-buckets with a trim: {nz_sub}.

Open loop: play(eye) reads only the single noisy release reading and never
touches the simulator or any external state.
"""

_SCALE = ({ks})
_GAIN = ({gs})
_BUCKET_GAIN = (
    {bgs},
)
_SUB_GAIN = (
    {sgs},
)
_SUB_SCALE = ({sss})
_FINGER = (0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4)
_PHASE = ({ph})
_SRC = '{tab}'


def _build():
    vals = [((ord(c) + 26) % 226 - 127) * .014 for c in _SRC]
    poses = [[vals[8 * j + p] for j in range(22)] for p in range(8)]
    out = []
    for sub in range(64):
        b = sub // 8
        bg = _BUCKET_GAIN[b]
        ks = _SCALE[b]
        sg = _SUB_GAIN[sub]
        ss = _SUB_SCALE[sub]
        rows = []
        for k in range(8):
            pose = poses[(b + k) % 8]
            rows.append([((((pose[j] * _GAIN[j]) * bg[_FINGER[j]]) * ks) * sg[_FINGER[j]]) * ss for j in range(22)])
        out.append(rows)
    return out


_POSES = _build()


def play(e):
    base = ((e[3] + 1j * e[4]) ** 1e-6).imag * -15278875 - 139.94 * e[2] + 18.299
    q = base % 48
    b = int(q / 6)
    r = q - 6 * b
    e2 = e[2]
    hb = 0 if e2 < 0.214 else (1 if e2 < 0.228 else (2 if e2 < 0.240 else 3))
    sub = b * 8 + (4 if e[3] >= 0 else 0) + hb
    off = _PHASE[sub]
    poses = _POSES[sub]
    return [], [[v for v in poses[int((off + r + i) / 6) % 8]] for i in range(48)]
'''

def sub_bucket(eye, b, nsplit=8):
    e2 = eye[2]; e3 = eye[3]
    if nsplit == 8:
        hb = 0 if e2 < 0.214 else (1 if e2 < 0.228 else (2 if e2 < 0.240 else 3))
        return b * 8 + (4 if e3 >= 0 else 0) + hb
    if nsplit == 4:
        return b * 4 + (2 if e3 >= 0 else 0) + (1 if e2 >= 0.228 else 0)
    if nsplit == 2:
        return b * 2 + (1 if e3 >= 0 else 0)
    raise ValueError(nsplit)

def player_with_phase(params, phase=None, nsplit=8):
    """Harness player for the phase+sub-trim policy (same math as generated script)."""
    import fast
    ensure_sub_defaults(params)
    tables = [table_for_sub(params, s) for s in range(64)]
    phase = list(phase) if phase is not None else [0]*64
    def f(eye):
        base = fast.base_phase(eye)
        q = base % 48
        b = int(q / 6)
        r = q - 6 * b
        sub = sub_bucket(eye, b, nsplit)
        off = phase[sub]
        poses = tables[sub]
        return np.zeros((0,22)), np.array([poses[int((off + r + i) / 6) % 8] for i in range(48)])
    return f
