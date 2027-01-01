import sys, json
from pathlib import Path
ROOT = Path('/Users/penglingwei/Documents/heuristic-learning/pen-spin')
sys.path.insert(0, '/tmp/penopt')
import harness

def orig_src():
    return (ROOT/'runtime/policies/365b.py').read_text()

def src_table():
    txt = orig_src()
    return txt.split("for c in'")[1].split("'[int")[0]

def make_scaled_script(scales):
    tab = src_table()
    ks = ', '.join(f'{float(k):.4f}' for k in scales)
    return f'''"""Hand-1-adapted open-loop policy for the original 16 mm pen.

Random hand #1 (hand-1) reshapes the Dex5-S finger links; the stock 365b.py
gesture table over-flexes that hand and the pen leaves its orbit after a few
seconds (1/128 passes).  This script keeps the same 8-gesture cycle and the
same release-reading phase rule, but scales the gesture amplitude per start
bucket: the shorter finger links of hand-1 need a slightly shallower flexion
to keep the same contact timing, so each of the 8 start buckets gets its own
gain k_b in [0.95, 0.975].  Tuned by black-box self-scoring on the CPU MuJoCo
simulator (same drop / control / pass rule as 365b.py).

Open loop: play(eye) reads only the single noisy release reading and never
touches the simulator or any external state.
"""

_SCALE = ({ks})
_SRC = '{tab}'


def _build():
    vals = [((ord(c) + 26) % 226 - 127) * .014 for c in _SRC]
    poses = [[vals[8 * j + p] for j in range(22)] for p in range(8)]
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
    scales = [0.965, 0.975, 0.975, 0.96, 0.955, 0.95, 0.965, 0.96]
    if len(sys.argv) > 1:
        scales = [float(x) for x in sys.argv[1].split(',')]
    script = make_scaled_script(scales)
    out = ROOT/'runtime/policies/365b-hand1.py'
    out.write_text(script)
    print('wrote', out, len(script.encode()), 'bytes')
