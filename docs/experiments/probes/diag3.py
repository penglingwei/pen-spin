import sys, numpy as np
sys.path.insert(0,'runtime')
import generate_hand_policies as G
raw,P=G._base_info('base')
print('P0[:4]',P[0][:4], 'P1[:4]',P[1][:4])
p=G.default_params(); p['scales']=[0.96]*8
sp=__import__('pathlib').Path('/tmp/penopt/tmp_emit.py')
G.emit_script('base','hand-2',p,{'passed':0},raw,sp)
G.verify_script(sp,'base',p)
print('emit+verify OK for default k=0.96')
