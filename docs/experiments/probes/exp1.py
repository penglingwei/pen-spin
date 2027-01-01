import sys, time, json
import numpy as np
sys.path.insert(0,'/tmp/penopt')
import harness

if __name__ == '__main__':
    P = harness.orig_P(); C0 = harness.init_C(P)
    t=time.time()
    with harness.Pool('hand-1', workers=10) as pool:
        print('pool up %.2fs'%(time.time()-t))
        t=time.time()
        res = pool.eval([C0])
        rows = res[0]
        print('baseline eval %.2fs'%(time.time()-t))
        print('passed', sum(r[1] for r in rows), 'turns sum', round(sum(r[2] for r in rows),1))
        by={}
        for r in rows: by.setdefault(r[6],[]).append(r)
        for b in sorted(by):
            rs=by[b]
            print(' bucket',b,'n',len(rs),'pass',sum(r[1] for r in rs),'meanTurns',round(sum(r[2] for r in rs)/len(rs),1),'maxTurns',round(max(r[2] for r in rs),1))
