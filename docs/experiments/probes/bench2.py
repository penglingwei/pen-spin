import sys, time
import numpy as np
sys.path.insert(0,'/tmp/penopt')
import harness
if __name__ == '__main__':
    P=harness.orig_P(); C0=harness.init_C(P)
    k=float(sys.argv[1]); nw=int(sys.argv[2]); ch=int(sys.argv[3])
    t=time.time()
    with harness.Pool('hand-1', workers=nw) as pool:
        res=harness.eval_dynamic(pool, [C0*k], chunk=ch)
    rows=res[0]; dt=time.time()-t
    simsec=sum((r[5] if r[5] is not None else 60.0) for r in rows)
    print(f'k={k} workers={nw} chunk={ch} wall={dt:.1f}s passed={sum(r[1] for r in rows)} simsec={simsec:.0f} speedup={simsec/dt:.0f}x', flush=True)
