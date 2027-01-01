import sys, json, time
import numpy as np
sys.path.insert(0,'/tmp/penopt')
import tick, policy_model, buckets, harness, fast

if __name__ == '__main__':
    params=json.load(open('/tmp/penopt/params_iter3.json'))
    phase=[int(json.load(open('/tmp/penopt/phase8.json'))['phase'].get(str(i),0)) for i in range(64)]
    C=policy_model.full_C(params)
    E=buckets.eye_table('hand-1')
    rows=json.load(open('/tmp/penopt/iter3_phase_rows.json'))['rows']
    fails=[r['seed'] for r in rows if not r['passed']]
    print('fails',len(fails), flush=True)
    tasks=[]; meta={}; cid=0
    for s in fails:
        eye=E[s]; base=fast.base_phase(eye); q=base%48; b=int(q/6)
        sub=policy_model.sub_bucket(eye,b,8); cur=6*phase[sub]
        for off in range(48):
            tasks.append((cid, C[b], off, [s])); meta[cid]=(s,off,b,sub,cur); cid+=1
    t=time.time()
    res=tick.eval_tick_tasks(tasks, workers=10)
    print('elapsed %.1f'%(time.time()-t), flush=True)
    out={}
    for i,(s,off,b,sub,cur) in meta.items():
        r=res[i][0]
        rec={'off':off,'passed':bool(r[1]),'turns':float(r[2]),'hit':r[5]}
        out.setdefault(str(s),{'b':b,'sub':sub,'cur':cur,'opts':[]})['opts'].append(rec)
    passes_by_seed={}
    for s,d in out.items():
        po=[o['off'] for o in d['opts'] if o['passed']]
        passes_by_seed[s]=po
        # non-passing near-miss top 5 by turns
        near=sorted([o for o in d['opts'] if not o['passed']], key=lambda o:-o['turns'])[:5]
        print(f"seed {s} b{d['b']} sub{d['sub']} cur_off={d['cur']} pass_offsets={po} | near fails: "+' '.join(f"off{o['off']}:{o['turns']:.1f}t/{o['hit']:.1f}s" for o in near), flush=True)
    json.dump({'by_seed':out,'passes_by_seed':passes_by_seed}, open('/tmp/penopt/tick_fails.json','w'))
