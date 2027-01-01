import sys, time, os
import numpy as np
sys.path.insert(0,'/tmp/penopt')
import harness
if __name__ == '__main__':
    P=harness.orig_P(); C0=harness.init_C(P)
    k=float(sys.argv[1]) if len(sys.argv)>1 else 1.0
    nw=int(sys.argv[2]) if len(sys.argv)>2 else 10
    t=time.time()
    with harness.Pool('hand-1', workers=nw) as pool:
        rows=harness.eval_sharded(pool, C0*k)
    dt=time.time()-t
    simsec=sum((r[5] if r[5] is not None else 60.0) for r in rows)
    passed=sum(r[1] for r in rows)
    print(f'k={k} workers={nw} wall={dt:.1f}s passed={passed} simsec={simsec:.0f} speedup={simsec/dt:.0f}x', flush=True)
