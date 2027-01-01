import sys, json, time, copy, collections
import numpy as np
sys.path.insert(0,'/tmp/penopt')
import tick, policy_model, buckets, harness, fast

def score(rows):
    s=0.0
    for r in rows:
        if r[1]: s+=100.0
        elif r[7] or not r[3]: pass
        else: s += min(r[2],10.0) + 5.0*min(r[5] if r[5] is not None else 60.0,60.0)/60.0
    return s

def mutations(params, sub):
    out=[]
    def mod(label, fn):
        p=copy.deepcopy(params); fn(p); out.append((label,p))
    base_scales=[1.0,-0.04,-0.03,-0.02,-0.015,-0.01,-0.005,0.005,0.01,0.015,0.02,0.03,0.04]
    for d in base_scales:
        mod(f'ss{1+d:+.3f}', lambda p,d=d: p['sub_scale'].__setitem__(sub, p['sub_scale'][sub]*(1+d)))
    for fi in range(5):
        for d in [-0.03,-0.02,-0.01,0.01,0.02,0.03]:
            def fn(p,fi=fi,d=d): p['sub_gain'][sub][fi]=p['sub_gain'][sub][fi]*(1+d)
            mod(f'g{fi}{1+d:+.3f}', fn)
    for d in [-0.02,-0.01,0.01,0.02]:
        for fi in range(5):
            for fd in [-0.02,0.02]:
                def fn(p,fi=fi,d=d,fd=fd):
                    p['sub_scale'][sub]=p['sub_scale'][sub]*(1+d)
                    p['sub_gain'][sub][fi]=p['sub_gain'][sub][fi]*(1+fd)
                mod(f'ss{1+d:+.3f}_g{fi}{1+fd:+.3f}', fn)
    return out

if __name__ == '__main__':
    params=policy_model.ensure_sub_defaults(json.load(open('/tmp/penopt/params_r5.json')))
    phase=json.load(open('/tmp/penopt/phase_tick4.json'))['phase']
    C=policy_model.full_C(params)
    E=buckets.eye_table('hand-1')
    groups={}
    seed_sub={}
    for s in harness.SEEDS:
        eye=E[s]; b=int((fast.base_phase(eye)%48)/6); sub=policy_model.sub_bucket(eye,b,8)
        groups.setdefault(sub,[]).append(s); seed_sub[s]=sub
    for k in groups: groups[k].sort()
    rows=json.load(open('/tmp/penopt/iter4_rows.json'))['rows']
    fails=[r['seed'] for r in rows if not r['passed']]
    fails_by_sub=collections.defaultdict(list)
    for s in fails: fails_by_sub[seed_sub[s]].append(s)
    print('failing subs:', {k:v for k,v in sorted(fails_by_sub.items())}, flush=True)
    # build candidate tasks
    tasks=[]; meta={}; cid=0
    cand_map={}
    for sub in sorted(fails_by_sub):
        muts=mutations(params, sub)
        cand_map[sub]=muts
        for label,p in muts:
            Csub=policy_model.table_for_sub(p, sub)
            tasks.append((cid, Csub, phase[sub], groups[sub]))
            meta[cid]=(sub,label,p)
            cid+=1
    print('tasks', len(tasks), flush=True)
    t=time.time()
    res=tick.eval_tick_tasks(tasks, workers=10)
    print('eval %.1fs'%(time.time()-t), flush=True)
    per=collections.defaultdict(list)
    for i,(sub,label,p) in meta.items():
        rs=res[i]
        per[sub].append((sum(1 for r in rs if r[1]), score(rs), label, p, rs))
    newp=copy.deepcopy(params)
    allrows=[]
    for sub in sorted(per):
        lst=per[sub]
        # current baseline score for this sub from known rows? compute from current table quickly is already among? no base candidate not included; derive by evaluating? we know pass count from iter4 rows for these seeds
        cur_pass=sum(1 for r in rows if seed_sub[r['seed']]==sub and r['passed'])
        cur_score=score([(r['seed'], r['passed'], r['turns'], r['touched'], r['touchTime'], r['hitTime'], r['startPose'], r['warning']) for r in rows if seed_sub[r['seed']]==sub])
        best=max(lst, key=lambda x:(x[0], x[1]))
        print(f'sub{sub} b{sub//8} seeds={groups[sub]} cur pass={cur_pass} -> best {best[2]} pass={best[0]} score={best[1]:.1f}', flush=True)
        if (best[0], best[1]) > (cur_pass, cur_score):
            newp['sub_gain'][sub]=list(best[3]['sub_gain'][sub])
            newp['sub_scale'][sub]=best[3]['sub_scale'][sub]
            print('   APPLIED', [round(x,5) for x in newp['sub_gain'][sub]], round(newp['sub_scale'][sub],5), flush=True)
    print('new trims:', {i:([round(x,4) for x in newp['sub_gain'][i]], round(newp['sub_scale'][i],4)) for i in range(64) if any(abs(x-1)>1e-12 for x in newp['sub_gain'][i]) or abs(newp['sub_scale'][i]-1)>1e-12}, flush=True)
    json.dump(newp, open('/tmp/penopt/params_r5_after.json','w'))
    # full 128 evaluation with per-sub tables
    tasks=[]; meta={}
    for sub,seeds in groups.items():
        tasks.append((sub, policy_model.table_for_sub(newp, sub), phase[sub], seeds)); meta[sub]=seeds
    res2=tick.eval_tick_tasks(tasks, workers=10)
    allrows=[]
    for sub, rs in res2.items(): allrows.extend(rs)
    allrows.sort(key=lambda r:r[0])
    passed=sum(1 for r in allrows if r[1])
    print('NEW TOTAL:', passed, '/128', flush=True)
    bb=collections.defaultdict(lambda:[0,0])
    for r in allrows: bb[r[6]][0]+=int(r[1]); bb[r[6]][1]+=1
    print('per bucket:', {k:tuple(v) for k,v in sorted(bb.items())}, flush=True)
    print('fails left:', [r[0] for r in allrows if not r[1]], flush=True)
