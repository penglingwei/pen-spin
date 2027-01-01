import sys, json
from pathlib import Path
ROOT = Path('/Users/penglingwei/Documents/heuristic-learning/pen-spin')
sys.path.insert(0, '/tmp/penopt')

FINGERS = {'index':[0,1,2,3],'little':[4,5,6,7,8],'middle':[9,10,11,12],'ring':[13,14,15,16],'thumb':[17,18,19,20,21]}
BASE_SCALES = [0.965, 0.975, 0.975, 0.96, 0.955, 0.95, 0.965, 0.96]

def src_table():
    txt = (ROOT/'runtime/policies/365b.py').read_text()
    return txt.split("for c in'")[1].split("'[int")[0]

def make_script(scales, finger_gains, title=''):
    tab = src_table()
    ks = ', '.join(f'{float(k):.4f}' for k in scales)
    gains = [1.0]*22
    for fn, mult in finger_gains.items():
        for j in FINGERS[fn]:
            gains[j] = float(mult)
    gs = ', '.join(f'{g:.4f}' for g in gains)
    desc = ' '.join(f'{fn} x{mult:.2f}' for fn, mult in finger_gains.items())
    return f'''"""Hand-1-adapted open-loop policy for the original 16 mm pen.

Random hand #1 (hand-1) reshapes the Dex5-S finger links, so the stock 365b.py
gesture table over-flexes that hand and the pen leaves its orbit after a few
seconds (1/128 passes).  This script keeps the same 8-gesture cycle, the same
176 pose constants and the same release-reading phase rule as 365b.py, and
applies two calibrated amplitude corrections found by black-box self-scoring
on the CPU MuJoCo simulator (same drop / control / pass rule as 365b.py):

  * per-start-bucket gain k_b (shorter links need slightly shallower flexion);
  * per-finger gain g_j (ring/thumb/middle reach and contact timing).

Gains: buckets k = ({ks}); fingers: {desc or 'none'}.

Open loop: play(eye) reads only the single noisy release reading and never
touches the simulator or any external state.
"""

_SCALE = ({ks})
_GAIN = ({gs})
_SRC = '{tab}'


def _build():
    vals = [((ord(c) + 26) % 226 - 127) * .014 for c in _SRC]
    poses = [[vals[8 * j + p] * _GAIN[j] for j in range(22)] for p in range(8)]
    return [[[v * _SCALE[b] for v in poses[(b + k) % 8]] for k in range(8)] for b in range(8)]


_POSES = _build()


def play(e):
    base = ((e[3] + 1j * e[4]) ** 1e-6).imag * -15278875 - 139.94 * e[2] + 18.299
    q = base % 48
    b = int(q / 6)
    r = q - 6 * b
    poses = _POSES[b]
    return [], [[v for v in poses[int((r + i) / 6) % 8]] for i in range(48)]
'''

if __name__ == '__main__':
    spec = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {'scales': BASE_SCALES, 'gains': {'ring':1.05,'thumb':1.05,'middle':1.02}}
    script = make_script(spec.get('scales', BASE_SCALES), spec.get('gains', {}))
    out = ROOT/'runtime/policies/365b-hand1.py'
    out.write_text(script)
    print('wrote', out, len(script.encode()), 'bytes')
