import sys, time
import numpy as np
sys.path.insert(0,'/tmp/penopt')
import harness

def play_loop_from_poses(poses, hold=6):
    # per-bucket table (8,22) with equal hold -> 48 ticks when hold=6
    arr = np.asarray(poses, float)
    loop = np.array([arr[i // hold % 8] for i in range(8*hold)])
    return lambda eye: (np.zeros((0,22)), loop)

def eval_custom(pool, loop, seeds=harness.SEEDS):
    # build a player that ignores eye and returns fixed loop
    import fast
    shards=pool.workers
    parts=[seeds[i::shards] for i in range(shards)]
    tasks=[]
    for part in parts:
        tasks.append(('custom', None, part, None, None, loop))
    return tasks

if __name__ == '__main__':
    P = harness.orig_P(); C0 = harness.init_C(P)
    seeds=harness.SEEDS
    variants=[]
    labels=[]
    # amplitude scale around 0
    for k in [0.85,0.9,0.95,0.97,1.03,1.05,1.1,1.15]:
        variants.append((C0*k, None)); labels.append(f'scale{k}')
    # per joint offset: index joints 0-3, thumb 17-21
    for name, idx, d in [('index+', [0,1,2,3], 0.05), ('index-',[0,1,2,3],-0.05), ('thumb+',[17,18,19,20,21],0.05), ('thumb-',[17,18,19,20,21],-0.05), ('middle+',[9,10,11,12],0.05), ('ring+',[13,14,15,16],0.05)]:
        C=C0.copy(); C[...,idx]+=d; variants.append((C,None)); labels.append(name)
    t=time.time()
    with harness.Pool('hand-1', workers=10) as pool:
        for (C,b),lab in zip(variants,labels):
            t0=time.time()
            rows = harness.eval_sharded(pool, C, seeds, b)
            passed=sum(r[1] for r in rows); turns=sum(r[2] for r in rows); maxhit=max((r[5] or 60) for r in rows)
            print(f'{lab:10s} passed={passed:3d} sumTurns={turns:7.1f} maxHit={maxhit:5.1f}  ({time.time()-t0:.1f}s)')
    print('total %.1fs'%(time.time()-t))
