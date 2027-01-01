import sys, json, math, numpy as np
sys.path.insert(0,'/tmp/penopt')
import harness, fast, mujoco, simulate

def eye_table(hand='hand-1'):
    m,fr=fast.hand_model(hand); d=mujoco.MjData(m)
    E={}
    for seed in harness.SEEDS:
        eye=simulate.drop(m,d,seed)
        E[seed]=np.array(eye,float)
    return E

def new_bucket(eye, kind):
    e3,e4,e5 = eye[3],eye[4],eye[5]
    yaw = math.atan2(e4,e3)  # radians, [-pi,pi]
    # unwrap to [0,2pi)
    ya = (yaw + math.pi) % (2*math.pi)
    ydeg = math.degrees(ya)
    z = eye[2]
    if kind=='yaw12_h2':
        yb = int(ydeg // 30) % 12
        hb = 0 if z < 0.228 else 1
        return yb*2+hb
    if kind=='yaw12':
        return int(ydeg // 30) % 12
    if kind=='yaw16_h2':
        return (int(ydeg // 22.5) % 16)*2 + (0 if z < 0.228 else 1)
    if kind=='yaw8_h2':
        return (int(ydeg // 45) % 8)*2 + (0 if z < 0.228 else 1)
    if kind=='yaw8_h3':
        hb = 0 if z < 0.218 else (1 if z < 0.238 else 2)
        return (int(ydeg // 45) % 8)*3 + hb
    if kind=='yaw12_h3':
        hb = 0 if z < 0.218 else (1 if z < 0.238 else 2)
        return (int(ydeg // 30) % 12)*3 + hb
    if kind=='yaw6_pitch2_h2':
        yb = int(ydeg // 60) % 6
        pb = 0 if e5 < 0 else 1
        hb = 0 if z < 0.228 else 1
        return (yb*2+pb)*2+hb
    if kind=='orig':
        bp = fast.base_phase(eye)
        return int((bp % 48)//6)
    raise ValueError(kind)
