import sys, json, time, os, argparse, copy
import numpy as np
sys.path.insert(0,'/tmp/penopt')
import harness, buckets, search, fast, policy_model

def bucket_seeds():
    E = buckets.eye_table('hand-1')
    groups = {}
    for s in harness.SEEDS:
        b = int((fast.base_phase(E[s]) % 48) // 6)
        groups.setdefault(b, []).append(s)
    for b in groups: groups[b].sort()
    return groups

def mutations(params, b, step, sstep):
    """yield (label, mutated params copy)"""
    out = []
    def mod(label, fn):
        p = copy.deepcopy(params); fn(p); out.append((label, p))
    mod(f'b{b}_base', lambda p: None)
    for d in (+sstep, -sstep):
        def fn(p, d=d): p['scales'][b] = max(0.85, min(1.12, p['scales'][b] * (1.0 + d)))
        mod(f'scale{1+d:.3f}', fn)
    for fi, fn_name in enumerate(policy_model.FINGER_ORDER):
        for d in (+step, -step):
            def fn(p, fi=fi, d=d):
                v = p['bucket_gain'][b][fi] * (1.0 + d)
                p['bucket_gain'][b][fi] = max(0.7, min(1.45, v))
            mod(f'{fn_name}{1+d:.3f}', fn)
    # a few combined moves that helped globally: ring+middle, thumb+middle
    for (a, c) in [(3, 2), (4, 2)]:
        for d in (+step, -step):
            def fn(p, a=a, c=c, d=d):
                for fi in (a, c):
                    p['bucket_gain'][b][fi] = max(0.7, min(1.45, p['bucket_gain'][b][fi] * (1.0 + d)))
            mod(f'{policy_model.FINGER_ORDER[a]}+{policy_model.FINGER_ORDER[c]}{1+d:.3f}', fn)
    return out

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', default='0.03,0.015,0.008')
    ap.add_argument('--state', default='/tmp/penopt/params_best.json')
    ap.add_argument('--out', default='/tmp/penopt/bucket_search.json')
    a = ap.parse_args()
    steps = [float(x) for x in a.steps.split(',')]
    params = json.load(open(a.state))
    groups = bucket_seeds()
    hist = []
    t_all = time.time()
    with harness.Pool('hand-1', workers=10) as pool:
        for step in steps:
            cands = []; labels = []; owners = []
            for b in range(8):
                for lab, p in mutations(params, b, step, step/3.0):
                    cands.append((policy_model.table_for_bucket(p, b), b))
                    labels.append(f'b{b}:{lab}'); owners.append((b, p))
            t = time.time()
            # evaluate: each candidate on its bucket seeds only
            tasks = []
            for i, ((C_b, b), lab) in enumerate(zip(cands, labels)):
                tasks.append((i, np.asarray(C_b, float), groups[b], b, None))
            res = {}
            for i, rows in pool.pool.imap_unordered(harness._eval_one, tasks):
                res[i] = rows
            dt = time.time() - t
            per_b = {b: [] for b in range(8)}
            for i, ((C_b, b), lab) in enumerate(zip(cands, labels)):
                rows = res[i]; s = search.summarize(rows); sc = search.score_rows(rows)
                per_b[b].append((sc, s['passed'], lab, owners[i][1], rows, s))
            improved = 0
            base_params = copy.deepcopy(params)
            new_params = copy.deepcopy(params)
            for b in range(8):
                per_b[b].sort(key=lambda x: -x[0])
                cur = next((x for x in per_b[b] if x[2].endswith('_base')), None)
                best = per_b[b][0]
                if cur is not None and best[0] > cur[0] + 1e-9:
                    # bucket b's fields are independent from other buckets: copy only its slice
                    bp = best[3]
                    new_params['scales'][b] = bp['scales'][b]
                    new_params['bucket_gain'][b] = list(bp['bucket_gain'][b])
                    # global gains are not mutated here but keep in sync for safety
                    new_params['gain'] = dict(bp['gain'])
                    improved += 1
                    print(f'step {step} b{b}: {cur[1]} -> {best[1]} ({best[2]}) score {cur[0]:.1f}->{best[0]:.1f} scale={new_params["scales"][b]:.4f} bg={[round(x,3) for x in new_params["bucket_gain"][b]]}', flush=True)
                else:
                    print(f'step {step} b{b}: keep {cur[1] if cur else "?"} (best alt {best[1]} {best[2]} {best[0]:.1f} vs {cur[0] if cur else 0:.1f})', flush=True)
            params = new_params
            hist.append({'step': step, 'improved': improved, 'elapsed': dt})
            tmp = a.out + '.tmp'
            json.dump({'params': params, 'history': hist}, open(tmp, 'w'))
            os.replace(tmp, a.out)
            print(f'== step {step} done: {improved}/8 buckets improved, {dt:.1f}s', flush=True)
    json.dump(params, open(a.state, 'w'))
    # quick full-128 summary
    C = policy_model.full_C(params)
    print('params:', json.dumps(params), flush=True)
    with harness.Pool('hand-1', workers=10) as pool:
        rows = harness.eval_dynamic(pool, [C], seeds=harness.SEEDS, chunk=2)[0]
    print('full-128:', json.dumps(search.summarize(rows)), flush=True)
    print('total elapsed %.1fs'%(time.time()-t_all), flush=True)
