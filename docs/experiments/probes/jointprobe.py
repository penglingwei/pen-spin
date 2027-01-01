import sys, json, time, random
sys.path.insert(0,'runtime')
import generate_hand_policies as G
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[f['factor'] for f in h['factors']] for h in rob['hands']}
    rng=random.Random(98765)
    for hand in ['hand-3','hand-4']:
        t0=time.time(); _i,buckets,subs=G.seed_groups(False); probe=G.strat_subset(buckets,3)
        cands=[]; labels=[]
        mid=list(range(9,13)); thumb=list(range(17,22))
        for w in range(160):
            p=G.default_params(); k=rng.uniform(0.84,1.16); p['scales']=[k]*8
            jg=[rng.uniform(0.82,1.18) for _ in range(22)]
            for j in mid+thumb: jg[j]=rng.uniform(0.50,1.55)
            p['joint_gain']=jg; labels.append('mw'); cands.append(p)
        for w in range(140):
            p=G.default_params(); k=rng.uniform(0.84,1.16); p['scales']=[k]*8
            p['joint_gain']=[rng.uniform(0.55,1.55) for _ in range(22)]
            q=rng.randrange(8); p['phase']=[6*q]*64; labels.append('allq'); cands.append(p)
        # geometry-based joint gain ratios
        import numpy as np
        FG=[[0,1,2,3],[4,5,6,7,8],[9,10,11,12],[13,14,15,16],[17,18,19,20,21]]
        fv=np.array(F[hand]); ratios=[]
        for f in range(5):
            idx=FG[f]; vals=fv[idx]; L=np.cumsum(vals[::-1])[::-1]; nom=np.arange(len(idx),0,-1); ratios.extend(L/nom)
        for alpha in [-2,-1.5,-1,-0.5,0.5,1,1.5,2]:
            for k in [0.90,0.94,0.97,1.0,1.03,1.06,1.10]:
                p=G.default_params(); p['scales']=[k]*8; p['joint_gain']=[float(r**alpha) for r in ratios]
                labels.append(f'dist{alpha}_{k}'); cands.append(p)
        with G.EvalPool('base',hand,F[hand],workers=10) as pool:
            res=pool.eval(cands, seeds=probe, chunk=2)
            ranked=sorted([(G.rank_key(rows),i) for i,rows in enumerate(res)], reverse=True)
            print(f'{hand} probe_top:', [(int(k[0]),round(k[1],1),labels[i]) for k,i in ranked[:8]], f'({time.time()-t0:.1f}s)', flush=True)
            top=[i for _,i in ranked[:8]]
            full=pool.eval([cands[i] for i in top], seeds=G.SEEDS)
        for i,rows in zip(top,full):
            p=cands[i]
            print('  full',labels[i],G.summarize(rows),'k',round(p['scales'][0],3),'jg',[round(x,2) for x in p['joint_gain']],'q',p['phase'][0]//6, flush=True)
            if G.summarize(rows)['passed']>0:
                json.dump(p, open(f'/tmp/penopt/joint_{hand}_{i}.json','w'))
