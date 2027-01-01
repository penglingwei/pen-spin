import sys, json, time
sys.path.insert(0,'runtime')
import generate_hand_policies as G
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[f['factor'] for f in h['factors']] for h in rob['hands']}
    for hand in ['hand-3','hand-4']:
        ck=G.load_ckpt('base',hand)
        p=ck['params'] if ck else G.default_params()
        spec=G.CFG_SPECS['base']; _info,buckets,subs=G.seed_groups(spec['thick'])
        probe=G.strat_subset(buckets,4)
        cands=[]
        for q in range(8):
            pp=json.loads(json.dumps(p)); pp['phase']=[6*q]*64; cands.append(pp)
        # per-sub random offsets too: 24 random per-sub phase configs
        import random; rng=random.Random(7)
        for _ in range(24):
            pp=json.loads(json.dumps(p)); pp['phase']=[rng.randrange(8)*6 for _ in range(64)]; cands.append(pp)
        t0=time.time()
        with G.EvalPool('base',hand,F[hand],workers=10) as pool:
            res=pool.eval(cands, seeds=probe, chunk=2)
        ranked=sorted([(G.rank_key(rows),i) for i,rows in enumerate(res)], reverse=True)
        print(f'{hand} probe_top:', [(int(k[0]),round(k[1],1),i) for k,i in ranked[:5]], f'({time.time()-t0:.1f}s)', flush=True)
        top=[i for _,i in ranked[:4]]
        with G.EvalPool('base',hand,F[hand],workers=10) as pool:
            full=pool.eval([cands[i] for i in top], seeds=G.SEEDS)
        for i,rows in zip(top,full):
            print('  full', i, G.summarize(rows), flush=True)
