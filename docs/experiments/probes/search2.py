import sys, json, time, math, os
import numpy as np
sys.path.insert(0,'/tmp/penopt')
import harness, buckets, search, fast

KIND = 'yaw12_h2'
E = buckets.eye_table('hand-1')
GROUPS = {}
for s in harness.SEEDS:
    GROUPS.setdefault(buckets.new_bucket(E[s], KIND), []).append(s)
for g in GROUPS: GROUPS[g].sort()
NS = len(GROUPS)

def best_initial_cands(b, scales=(0.95,0.96,0.97,0.98)):
    """candidate C tables from original rotations around dominant orig bucket."""
    seeds = GROUPS[b]
    # dominant original bucket
    from collections import Counter
    orig = Counter(int((fast.base_phase(E[s]) % 48)//6) for s in seeds)
    dom = orig.most_common(1)[0][0]
    cands=[]
    for rot in [(dom-1)%8, dom, (dom+1)%8]:
        for k in scales:
            cands.append((search.C0[rot]*k, f'rot{rot}_k{k}'))
    return cands

def save_state(path, state):
    tmp = path + '.tmp'
    json.dump(state, open(tmp,'w'))
    os.replace(tmp, path)

def run_bucket(pool, b, rounds=8, pop=20, seed=0, init_rounds=0, state=None, log=print):
    rng = np.random.default_rng(seed + 1000*b)
    seeds = GROUPS[b]
    if state is None:
        state = {'bucket': b, 'seeds': seeds, 'best_C': None, 'best_score': -1, 'best_passed': -1, 'history': [], 'evals': 0}
    # initial candidates
    if state['best_C'] is None:
        cands = best_initial_cands(b)
        res = harness.eval_dynamic(pool, [(C, b) for C,_ in cands], seeds=seeds, chunk=2)
        scored=[]
        for i,(C,lab) in enumerate(cands):
            rows=res[i]; sc=search.score_rows(rows); s=search.summarize(rows)
            scored.append((sc, s['passed'], lab, C, s))
        scored.sort(key=lambda x:-x[0])
        sc,p,lab,C,s = scored[0]
        state.update(best_C=C.tolist(), best_score=sc, best_passed=p, evals=state['evals']+len(cands))
        state['init'] = [(round(x[0],1), x[1], x[2]) for x in scored[:5]]
        log(f"b{b} n={len(seeds)} init best {lab} score={sc:.1f} pass={p} {s} | top={state['init'][:3]}", flush=True)
        save_state('/tmp/penopt/pilot_state.json', STATE)
    # ES loop
    best_C = np.array(state['best_C'])
    for r in range(rounds):
        sigma_choices = [0.004,0.007,0.011,0.016,0.024,0.036]
        cands=[]; labels=[]
        for j in range(pop):
            if j < pop*0.6:
                sig = sigma_choices[rng.integers(0,len(sigma_choices))]
                cands.append((search.mutate_full(best_C, rng, sig), b)); labels.append(f'full{sig:.3f}')
            elif j < pop*0.8:
                sig = sigma_choices[rng.integers(0,len(sigma_choices))]
                cands.append((search.mutate_struct(best_C, rng, sig), b)); labels.append(f'jsc{sig:.3f}')
            else:
                sig = sigma_choices[rng.integers(0,len(sigma_choices))]
                cands.append((search.mutate_scale(best_C, rng, sig), b)); labels.append(f'scl{sig:.3f}')
        res = harness.eval_dynamic(pool, cands, seeds=seeds, chunk=2)
        scored=[]
        for i,(cand,lab) in enumerate(zip(cands,labels)):
            C = cand[0] if isinstance(cand, tuple) else cand
            rows=res[i]
            sc=search.score_rows(rows); s=search.summarize(rows)
            scored.append((sc, s['passed'], lab, C, s))
        scored.sort(key=lambda x:-x[0])
        state['evals'] += pop
        if scored[0][0] > state['best_score']:
            state['best_score']=scored[0][0]; state['best_passed']=scored[0][1]
            best_C = scored[0][3].copy(); state['best_C']=best_C.tolist()
        state['history'].append({'round':r,'best':state['best_score'],'passed':state['best_passed'],'round_best':scored[0][0],'round_passed':scored[0][1],'lab':scored[0][2],'summary':scored[0][4]})
        top3=[(round(x[0],1),x[1],x[2]) for x in scored[:3]]
        log(f"b{b} r{r} best(score={state['best_score']:.1f} pass={state['best_passed']}) round_top={top3}", flush=True)
        save_state('/tmp/penopt/pilot_state.json', STATE)
    return state

STATE = {'buckets': {}}

if __name__ == '__main__':
    which = [int(x) for x in sys.argv[1].split(',')] if len(sys.argv)>1 else [2,10]
    rounds = int(sys.argv[2]) if len(sys.argv)>2 else 8
    pop = int(sys.argv[3]) if len(sys.argv)>3 else 20
    state = json.load(open('/tmp/penopt/pilot_state.json')) if os.path.exists('/tmp/penopt/pilot_state.json') else {'buckets': {}}
    STATE = state
    with harness.Pool('hand-1', workers=10) as pool:
        for b in which:
            st = state['buckets'].get(str(b))
            if st is not None: st['best_C'] = np.array(st['best_C']).tolist() if st.get('best_C') is not None else None
            st = run_bucket(pool, b, rounds=rounds, pop=pop, seed=42, state=st)
            st['best_C'] = st['best_C'] if not isinstance(st['best_C'], list) else st['best_C']
            state['buckets'][str(b)] = st
            save_state('/tmp/penopt/pilot_state.json', state)
