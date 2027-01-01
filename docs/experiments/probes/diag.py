import sys, json, numpy as np, runpy, mujoco
sys.path.insert(0,'/tmp/penopt')
sys.path.insert(0,'runtime')
import simulate, buckets, fast, generate_hand_policies as G

ck=json.load(open('data/hand-policies/base__hand-2.json'))
params=ck['params']; print('stage',ck['stage'],'metrics',ck['metrics']['full'],'gains',params['gain'],'scales',params['scales'])
raw,P=G._base_info('base')
# emit to temp and compare
G.emit_script('base','hand-2',params,{'passed':0},raw,G.cp if hasattr(G,'cp') else __import__('pathlib').Path('/tmp/penopt/tmp_emit.py'))
sp='/tmp/penopt/tmp_emit.py'
m,_=simulate.load_scene('runtime/scene.npz',False); d=mujoco.MjData(m)
mp=G.player_from_params(P,params); play=runpy.run_path(sp)['play']
for seed in [845230,845231]:
    eye=simulate.drop(m,d,seed)
    a=np.array(mp(eye)[1]); b=np.array(play(eye)[1])
    print('seed',seed,'equal',np.array_equal(a,b),'maxdiff',np.max(np.abs(a-b)))
    if not np.array_equal(a,b):
        idx=np.argwhere(a!=b)[:5]; print('diff idx',idx)
        for i,j in idx[:3]: print(i,j,a[i,j],b[i,j])
# compare eyes and subset
E=buckets.eye_table('hand-1')
info,B,S=G.seed_groups(False)
sub=G.strat_subset(B,6)
print('subset len',len(sub),'first',sub[:8])
print('pilot subset',G.strat_subset(G.seed_groups(False)[1],6)[:8])
# compare eye from seed_groups vs buckets
m2,_=simulate.load_scene('runtime/scene.npz',False); d2=mujoco.MjData(m2)
bad=0
for s in G.SEEDS:
    eye=simulate.drop(m2,d2,s)
    if not np.array_equal(eye, np.array(E[s])): bad+=1
print('eye mismatch count vs buckets',bad)
# k scores on sel subset via EvalPool
with G.EvalPool('base','hand-2',[1.0]*22,workers=4) as pool:
    ks=[0.92,0.95,0.98,1.0,1.06]
    cands=[]
    for k in ks:
        p=G.default_params(); p['scales']=[k]*8; cands.append(p)
    res=pool.eval(cands,seeds=sub)
    for k,rows in zip(ks,res): print('k',k,G.summarize(rows))
    # compare with fast on same params using harness on same seeds
import harness
P16=P
with harness.Pool('hand-2',False,workers=4) as hp:
    C0=harness.init_C(P16)
    rs=harness.eval_dynamic(hp,[C0*k for k in ks],seeds=sub,chunk=2)
    for k,rows in zip(ks,rs):
        print('fast k',k,'pass',sum(1 for r in rows if r[1]),'turns',round(sum(r[2] for r in rows),1))
