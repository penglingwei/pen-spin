"""Hand-1-adapted open-loop policy for the original 16 mm pen.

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

Global finger gains: index x1.000, little x1.000, middle x1.020, ring x1.060, thumb x1.050.
Per-bucket scales: (0.9698249999999998, 0.975, 0.975, 0.9696, 0.955, 0.95, 0.965, 0.9696).
Non-zero start-phase tick offsets (sub-bucket: ticks): [(6, 46), (7, 47), (9, 1), (10, 6), (14, 46), (18, 42), (22, 47), (23, 3), (24, 46), (27, 36), (29, 2), (32, 39), (34, 3), (38, 42), (42, 38), (43, 47), (50, 1), (55, 42), (60, 42), (61, 42), (62, 4)].
Sub-buckets with a trim: [6, 13, 22, 24, 42, 51, 52, 53, 54, 59].

Open loop: play(eye) reads only the single noisy release reading and never
touches the simulator or any external state.
"""

_SCALE = (0.9698249999999998, 0.975, 0.975, 0.9696, 0.955, 0.95, 0.965, 0.9696)
_GAIN = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.02, 1.02, 1.02, 1.02, 1.06, 1.06, 1.06, 1.06, 1.05, 1.05, 1.05, 1.05, 1.05)
_BUCKET_GAIN = (
    (1.0, 0.992, 1.0, 1.0, 1.0),
    (0.985, 1.0, 1.0, 1.0, 1.0),
    (0.97, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.015, 1.0),
    (1.0, 1.0, 0.97712, 1.0, 0.992),
    (1.0, 1.0, 1.0, 0.97, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.015, 1.0),
)
_SUB_GAIN = (
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 0.98, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.01, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (0.99, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.02, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 0.99, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.02),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0),
)
_SUB_SCALE = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.01, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.99, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.005, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.99, 0.985, 1.0, 0.99, 1.0, 1.0, 1.0, 1.0, 0.995, 1.0, 1.0, 1.0, 1.0)
_FINGER = (0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4)
_PHASE = (0, 0, 0, 0, 0, 0, 46, 47, 0, 1, 6, 0, 0, 0, 46, 0, 0, 0, 42, 0, 0, 0, 47, 3, 46, 0, 0, 36, 0, 2, 0, 0, 39, 0, 3, 0, 0, 0, 42, 0, 0, 0, 38, 47, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 42, 0, 0, 0, 0, 42, 42, 4, 0)
_SRC = 'Æ«x¤sUɡų|Ŧ®kbLYrZ2S<ûS>9:.=^QU78nŬng%UJYC<7/827;4KtŤ`_dEţ4);X-1F3+IPCVA@ÇżƀŻ|gwų|šbjw[bL^ 55PG7V,"D?=`HbŲ~`Ű£ƁŸbfFgeq}ŧpO=ÛE?[?8K.5IL@K<%4$ý%EÔá/c]";AI8ɡŬqŹuq¢ŰR0viX?![ìfohq#Èä'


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
