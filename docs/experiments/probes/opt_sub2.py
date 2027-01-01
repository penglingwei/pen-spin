import sys, json, time, copy, collections, itertools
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

TARGETS=[13,51,52,54,56]

def gen_mutations(base_params, sub):
    out=[]
    seen=set()
    def add(label, fn):
        p=copy.deepcopy(base_params); fn(p)
        key=(tuple(round(x,8) for x in p['sub_gain'][sub]), round(p['sub_scale'][sub],8))
        if key in seen: return
        seen.add(key); out.append((label,p))
    add('base', lambda p: None)
    # scale only
    for d in [-0.06,-0.05,-0.04,-0.03,-0.02,-0.015,-0.01,-0.0075,-0.005,-0.0025,0.0025,0.005,0.0075,0.01,0.015,0.02,0.03,0.04,0.05,0.06]:
        add(f'ss{1+d:+.4f}', lambda p,d=d: p['sub_scale'].__setitem__(sub, p['sub_scale'][sub]*(1+d)))
    # single finger
    for fi in range(5):
        for d in [-0.05,-0.04,-0.03,-0.02,-0.015,-0.01,-0.005,-0.0025,0.0025,0.005,0.01,0.015,0.02,0.03,0.04,0.05]:
            def fn(p,fi=fi,d=d): p['sub_gain'][sub][fi]=p['sub_gain'][sub][fi]*(1+d)
            add(f'g{fi}{1+d:+.4f}', fn)
    # scale x finger combos
    for sd in [-0.02,-0.01,0.01,0.02]:
        for fi in range(5):
            for fd in [-0.02,0.02]:
                def fn(p,fi=fi,sd=sd,fd=fd):
                    p['sub_scale'][sub]=p['sub_scale'][sub]*(1+sd)
                    p['sub_gain'][sub][fi]=p['sub_gain'][sub][fi]*(1+fd)
                add(f'ss{1+sd:+.2f}_g{fi}{1+fd:+.2f}', fn)
    # two-finger small combos
    for fi,fj in itertools.combinations(range(5),2):
        for fd in [-0.02,0.02]:
            def fn(p,fi=fi,fj=fj,fd=fd):
                p['sub_gain'][sub][fi]=p['sub_gain'][sub][fi]*(1+fd)
                p['sub_gain'][sub][fj]=p['sub_gain'][sub][fj]*(1+fd)
            add(f'g{fi}{fj}{1+fd:+.2f}', fn)
    return out

if __name__ == '__main__':
    base=policy_model.ensure_sub_defaults(json.load(open('/tmp/penopt/params_r5.json')))
    cur=policy_model.ensure_sub_defaults(json.load(open('/tmp/penopt/params_r5_after.json')))
    phase=json.load(open('/tmp/penopt/phase_tick4.json'))['phase']
    E=buckets.eye_table('hand-1')
    groups={}; seed_sub={}
    for s in harness.SEEDS:
        eye=E[s]; b=int((fast.base_phase(eye)%48)/6); sub=policy_model.sub_bucket(eye,b,8)
        groups.setdefault(sub,[]).append(s); seed_sub[s]=sub
    for k in groups: groups[k].sort()
    tasks=[]; meta={}; cid=0
    for sub in TARGETS:
        starts=[('cur',cur)]
        # also baseline start if different
        if any(abs(cur['sub_gain'][sub][i]-base['sub_gain'][sub][i])>1e-12 for i in range(5)) or abs(cur['sub_scale'][sub]-base['sub_scale'][sub])>1e-12:
            starts.append(('base',base))
        for tag,p0 in starts:
            for label,p in gen_mutations(p0, sub):
                Csub=policy_model.table_for_sub(p, sub)
                tasks.append((cid, Csub, phase[sub], groups[sub]))
                meta[cid]=(sub,tag,label,p); cid+=1
    print('subs',TARGETS,'tasks',len(tasks), flush=True)
    t=time.time()
    res=tick.eval_tick_tasks(tasks, workers=10)
    print('eval %.1fs'%(time.time()-t), flush=True)
    per=collections.defaultdict(list)
    for i,(sub,tag,label,p) in meta.items():
        rs=res[i]; per[sub].append((sum(1 for r in rs if r[1]), score(rs), tag, label, p))
    newp=copy.deepcopy(cur)
    for sub in TARGETS:
        lst=per[sub]
        lst.sort(key=lambda x:(-x[0], -x[1]))
        best=lst[0]
        # count current pass for sub
        cur_pass=len(groups[sub])-sum(1 for s in groups[sub] if s in [845243,845249,845253,845288,845354])
        print(f'sub{sub} n={len(groups[sub])} seeds={groups[sub]} best: {best[2]}:{best[3]} pass={best[0]} score={best[1]:.1f} | top5:', [(x[0],x[1],x[2]+':'+x[3]) for x in lst[:5]], flush=True)
        if best[0] >= cur_pass:  # keep/apply any improvement or same-pass best; only replace if pass count same or better
            # only apply if strictly better pass count or (same pass count and current trim not already better score?)
            newp['sub_gain'][sub]=list(best[4]['sub_gain'][sub]); newp['sub_scale'][sub]=best[4]['sub_scale'][sub]
    print('chosen trims:', {i:([round(x,5) for x in newp['sub_gain'][i]], round(newp['sub_scale'][i],5)) for i in TARGETS}, flush=True)
    json.dump(newp, open('/tmp/penopt/params_r5_after2.json','w'))
    # full eval
    tasks=[]; 
    for sub,seeds in groups.items():
        tasks.append((sub, policy_model.table_for_sub(newp, sub), phase[sub], seeds))
    res2=tick.eval_tick_tasks(tasks, workers=10)
    allrows=[]
    for sub,rs in res2.items(): allrows.extend(rs)
    allrows.sort(key=lambda r:r[0])
    passed=sum(1 for r in allrows if r[1])
    print('NEW TOTAL:', passed, '/128', flush=True)
    print('fails:', [r[0] for r in allrows if not r[1]], flush=True)
