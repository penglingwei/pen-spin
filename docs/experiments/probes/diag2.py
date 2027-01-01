import sys, json, numpy as np, runpy, mujoco
sys.path.insert(0,'runtime')
import simulate, generate_hand_policies as G
from pathlib import Path
ck=json.load(open('data/hand-policies/base__hand-2.json'))
params=ck['params']; print('gains',params['gain'],'scales',params['scales'])
raw,P=G._base_info('base')
print('raw len',len(raw),'P shape',P.shape,'P0[:3]',P[0][:3])
sp=Path('/tmp/penopt/tmp_emit.py')
G.emit_script('base','hand-2',params,{'passed':0},raw,sp)
ns=runpy.run_path(str(sp))
print('ns _SRC len',len(ns['_SRC']),'equal raw?',ns['_SRC']==raw)
print('ns _GAIN',ns['_GAIN'][:10])
print('ns _SCALE',ns['_SCALE'])
print('ns poses 0[:3]',ns['_POSES'][0][0][:3], 'model tables[0][0][:3]',G.build_tables(P,params)[0][0][:3])
m,_=simulate.load_scene('runtime/scene.npz',False); d=mujoco.MjData(m)
for seed in [845230]:
    eye=simulate.drop(m,d,seed)
    print('eye',eye[:3],eye[3])
    a=np.array(G.player_from_params(P,params)(eye)[1]); b=np.array(ns['play'](eye)[1])
    print('model first',a[0][:6]); print('script first',b[0][:6])
    print('model last',a[-1][:3]); print('script last',b[-1][:3])
    print('equal',np.array_equal(a,b),'maxdiff',np.max(np.abs(a-b)))
