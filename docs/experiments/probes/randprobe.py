import sys, json, random, time
sys.path.insert(0,'runtime')
import generate_hand_policies as G
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[f['factor'] for f in h['factors']] for h in rob['hands']}
    cases=[('base','hand-3'),('base','hand-4')]
    for cfg,hand in cases:
        t0=time.time()
        spec=G.CFG_SPECS[cfg]; _info,buckets,subs=G.seed_groups(spec['thick'])
        probe=G.strat_subset(buckets,3)
        with G.EvalPool(cfg,hand,F[hand],workers=10) as pool:
            p,r=G._random_global(pool,buckets,print,n=200)
        print(f'== {cfg}:{hand} random result {G.summarize(r)} ({time.time()-t0:.1f}s)', flush=True)
        if G.summarize(r)['passed']>0:
            # save as checkpoint so generator can continue? for now dump params
            json.dump(p, open(f'/tmp/penopt/random_{cfg}_{hand}.json','w'))
