import sys, json, time, random
import numpy as np
sys.path.insert(0,'runtime')
import generate_hand_policies as G
def encode(P):
    return ''.join(chr((round(float(P[p][j])/0.014)+101)%226) for j in range(22) for p in range(8))
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[f['factor'] for f in h['factors']] for h in rob['hands']}
    raw0,P0=G._base_info('base')
    rawT,PT=G._base_info('thick-adj')
    rng=random.Random(2718)
    tables=[('orig',P0),('rev',P0[::-1]),('thick',PT),('thickrev',PT[::-1])]
    for i in range(20):
        order=list(range(8)); rng.shuffle(order); tables.append((f'perm{i}',P0[order]))
    KGRID=[0.90,0.94,0.97,1.00,1.03,1.06,1.10]
    for hand in ['hand-3','hand-4']:
        t0=time.time(); _i,buckets,subs=G.seed_groups(False); probe=G.strat_subset(buckets,3)
        for tname,P in tables:
            raw=encode(P)
            text="for c in'"+raw+"'[int"
            cands=[]
            for k in KGRID:
                p=G.default_params(); p['scales']=[k]*8; cands.append(p)
            with G.EvalPool('base',hand,F[hand],workers=10,table_text=text) as pool:
                res=pool.eval(cands, seeds=probe, chunk=2)
            top=sorted([(G.rank_key(rows),k) for k,rows in zip(KGRID,res)], reverse=True)[:2]
            if top[0][0][0]>0 or top[0][0][1]>40:
                print(f'{hand} table={tname} probe top={[(int(k[0]),round(k[1],1),kk) for k,kk in top]} ({time.time()-t0:.1f}s)', flush=True)
                for key,kk in top[:2]:
                    if key[0]>0:
                        with G.EvalPool('base',hand,F[hand],workers=10,table_text=text) as pool:
                            p=G.default_params(); p['scales']=[kk]*8
                            full=pool.eval([p], seeds=G.SEEDS)[0]
                        print('  FULL', tname, kk, G.summarize(full), flush=True)
        print(f'{hand} table probe done ({time.time()-t0:.1f}s)', flush=True)
