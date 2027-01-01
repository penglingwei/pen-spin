import sys, json, time
import numpy as np
sys.path.insert(0,'/tmp/penopt')
import tick, policy_model, buckets, harness, fast

def rowdict(rs):
    return [dict(seed=r[0], passed=bool(r[1]), turns=float(r[2]), touched=bool(r[3]), touchTime=r[4], hitTime=r[5], startPose=r[6], warning=bool(r[7])) for r in rs]

def score(rows):
    s=0.0
    for r in rows:
        if r[1]: s+=100.0
        elif r[7] or not r[3]: pass
        else: s += min(r[2],10.0) + 5.0*min(r[5] if r[5] is not None else 60.0,60.0)/60.0
    return s

if __name__ == '__main__':
    params=json.load(open('/tmp/penopt/params_iter3.json'))
    qphase=[int(json.load(open('/tmp/penopt/phase8.json'))['phase'].get(str(i),0)) for i in range(64)]
    cur=[6*q for q in qphase]
    C=policy_model.full_C(params)
    E=buckets.eye_table('hand-1')
    groups={}
    for s in harness.SEEDS:
        eye=E[s]; b=int((fast.base_phase(eye)%48)/6); sub=policy_model.sub_bucket(eye,b,8)
        groups.setdefault(sub,[]).append(s)
    for k in groups: groups[k].sort()
    tf=json.load(open('/tmp/penopt/tick_fails.json'))
    by=tf['by_seed']; pbs=tf['passes_by_seed']
    fails_by_sub={}
    for s,d in by.items(): fails_by_sub.setdefault(int(d['sub']),[]).append(int(s))
    cand={}
    for sub in range(64):
        if sub not in groups:
            continue
        if sub not in fails_by_sub:
            cand[sub]=[cur[sub]]; continue
        cs={cur[sub]}
        for s in fails_by_sub[sub]:
            cs.update(int(x) for x in pbs[str(s)])
            near=sorted([o for o in by[str(s)]['opts'] if not o['passed']], key=lambda o:-o['turns'])[:2]
            cs.update(int(o['off']) for o in near)
        cand[sub]=sorted(cs)
    tasks=[]; meta={}; cid=0
    for sub, offs in cand.items():
        b=sub//8
        for off in offs:
            tasks.append((cid, C[b], off, groups[sub])); meta[cid]=(sub,off); cid+=1
    t=time.time()
    res=tick.eval_tick_tasks(tasks, workers=10)
    print('eval %.1fs, %d tasks'%(time.time()-t,len(tasks)), flush=True)
    per_sub={}
    for i,(sub,off) in meta.items():
        rows=res[i]; per_sub.setdefault(sub,[]).append((sum(1 for r in rows if r[1]), score(rows), off, rows))
    new=list(cur)
    for sub in sorted(per_sub):
        lst=per_sub[sub]
        # tie-break: prefer current offset if pass count and score equal
        best=max(lst, key=lambda x:(x[0], x[1], 1 if x[2]==cur[sub] else 0))
        cur_rec=next(x for x in lst if x[2]==cur[sub])
        if best[2]!=cur[sub]:
            print(f'sub{sub} b{sub//8} n={len(groups[sub])}: cur off={cur[sub]} pass={cur_rec[0]} score={cur_rec[1]:.1f} -> off={best[2]} pass={best[0]} score={best[1]:.1f}', flush=True)
        new[sub]=best[2]
    # evaluate full 128 with new phase
    tasks=[(sub, C[sub//8], new[sub], groups[sub]) for sub in groups]
    res2=tick.eval_tick_tasks(tasks, workers=10)
    allrows=[]
    for sub, rows in res2.items(): allrows.extend(rows)
    allrows.sort(key=lambda r:r[0])
    passed=sum(1 for r in allrows if r[1])
    print('NEW TOTAL:', passed, '/128', flush=True)
    # per-bucket
    import collections
    bb=collections.defaultdict(lambda:[0,0])
    for r in allrows: bb[r[6]][0]+=int(r[1]); bb[r[6]][1]+=1
    print('per bucket:', {k:tuple(v) for k,v in sorted(bb.items())}, flush=True)
    json.dump({'phase':new,'passed':passed,'rows':rowdict(allrows)}, open('/tmp/penopt/tick_select.json','w'))
    print('nonzero phase:', {i:v for i,v in enumerate(new) if v!=cur[i]}, flush=True)
