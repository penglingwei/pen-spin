import sys, time, json
import numpy as np
sys.path.insert(0,'/tmp/penopt')
import harness

if __name__ == '__main__':
    P = harness.orig_P(); C0 = harness.init_C(P)
    seeds=harness.SEEDS
    ks=[float(x) for x in sys.argv[1].split(',')] if len(sys.argv)>1 else [0.94,0.945,0.95,0.955,0.96,0.965,0.97,0.975,0.98,0.985,0.99]
    results={}
    with harness.Pool('hand-1', workers=10) as pool:
        for k in ks:
            t0=time.time()
            rows = harness.eval_sharded(pool, C0*k, seeds)
            passed=sum(r[1] for r in rows); turns=sum(r[2] for r in rows); maxhit=max((r[5] or 60) for r in rows)
            print(f'k={k:.4f} passed={passed:3d} rate={passed/128:.3f} sumTurns={turns:7.1f} maxHit={maxhit:5.1f} ({time.time()-t0:.1f}s)', flush=True)
            results[k]={'passed':passed,'rows':rows}
    json.dump({str(k):{'passed':v['passed'],'rows':v['rows']} for k,v in results.items()}, open('/tmp/penopt/scan_k.json','w'))
