import sys, json, time, random
sys.path.insert(0,'runtime')
import generate_hand_policies as G
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[f['factor'] for f in h['factors']] for h in rob['hands']}
    rng=random.Random(424242)
    for hand in ['hand-3','hand-4']:
        t0=time.time()
        _info,buckets,subs=G.seed_groups(False)
        probe=G.strat_subset(buckets,3)
        cands=[]
        # wave A: extreme global k + per-finger gains
        for _ in range(160):
            p=G.default_params(); k=rng.uniform(0.78,1.22); p['scales']=[k]*8
            p['gain']=[rng.uniform(0.55,1.60) for _ in range(5)]
            cands.append(p)
        # wave B: same + random global pose rotation
        for _ in range(80):
            p=G.default_params(); k=rng.uniform(0.78,1.22); p['scales']=[k]*8
            p['gain']=[rng.uniform(0.55,1.60) for _ in range(5)]
            q=rng.randrange(8); p['phase']=[6*q]*64
            cands.append(p)
        with G.EvalPool('base',hand,F[hand],workers=10) as pool:
            res=pool.eval(cands, seeds=probe, chunk=2)
            ranked=sorted([(G.rank_key(rows),i) for i,rows in enumerate(res)], reverse=True)
            print(f'{hand} probe_top:', [(int(k[0]),round(k[1],1),i) for k,i in ranked[:6]], f'({time.time()-t0:.1f}s)', flush=True)
            top=[i for key,i in ranked[:6]]
            full=pool.eval([cands[i] for i in top], seeds=G.SEEDS)
        for i,rows in zip(top,full):
            p=cands[i]
            print('  full',i,G.summarize(rows),'k',round(p['scales'][0],3),'gains',[round(x,3) for x in p['gain']],'q',p['phase'][0]//6, flush=True)
            if G.summarize(rows)['passed']>0:
                json.dump(p, open(f'/tmp/penopt/extreme_{hand}_{i}.json','w'))
