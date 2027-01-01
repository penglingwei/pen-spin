import sys, json, time
import numpy as np
sys.path.insert(0,'runtime')
import generate_hand_policies as G
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[float(f['factor']) for f in h['factors']] for h in rob['hands']}
    hand='hand-3'; raw0,P0=G._base_info('base'); P0=np.array(P0)
    old=json.load(open('data/hand-policies/base__hand-3.json'))['params']
    g3=list(old['gain']); g5=list(G.load_library()[('base','hand-5')]['gain'])
    info,buckets,subs=G.seed_groups(False)
    print('bucket sizes',[len(buckets[b]) for b in range(8)],flush=True)
    t0=time.time(); rows_out=[]
    with G.EvalPool('base',hand,F[hand],workers=10) as pool:
        for b in range(8):
            seeds=buckets[b]
            # candidates: hold 6 gains g3 / hold10 gains g5, offsets 0,6,..42
            cands=[]; labels=[]
            for gn,g,hold in [('g3',g3,6),('g5',g5,10)]:
                for off in range(0,48,6):
                    p=G.default_params(); p['table_override']=P0.tolist(); p['scales']=[0.94]*8; p['gain']=list(g); p['hold']=hold; p['holds']=[hold]*8
                    ph=[0]*64
                    for s in range(b*8,b*8+8): ph[s]=off
                    p['phase']=ph
                    cands.append(p); labels.append(f'b{b}_{gn}_off{off}')
            res=pool.eval(cands, seeds=list(seeds))
            scored=sorted([(G.rank_key(r),i,r) for i,r in enumerate(res)], reverse=True)
            best=scored[0]; rows_out.append((b,labels[best[1]],best[0],G.summarize(best[2]),[round(x[2],2) for x in best[2]]))
            print(f'bucket{b}: best {labels[best[1]]} key={best[0]} {G.summarize(best[2])} turns={[round(x[2],2) for x in best[2]]} ({time.time()-t0:.1f}s)',flush=True)
            # refine best neighbourhood with 1-tick offsets if any pass or high turns
            if best[0][0]>0 or best[0][1]>25:
                off0=int(labels[best[1]].split('off')[-1]); gn=labels[best[1]].split('_')[1]
                g=g3 if gn=='g3' else g5; hold=6 if gn=='g3' else 10
                cands2=[]; labels2=[]
                for off in range(max(0,off0-5),min(48,off0+6)):
                    for h2 in ([hold] if hold==6 else [6,10,14]):
                        p=G.default_params(); p['table_override']=P0.tolist(); p['scales']=[0.94]*8; p['gain']=list(g); p['hold']=h2; p['holds']=[h2]*8
                        ph=[0]*64
                        for s in range(b*8,b*8+8): ph[s]=off
                        p['phase']=ph
                        cands2.append(p); labels2.append(f'b{b}_{gn}_off{off}_h{h2}')
                res2=pool.eval(cands2, seeds=list(seeds))
                sc2=sorted([(G.rank_key(r),i,r) for i,r in enumerate(res2)], reverse=True)
                print('  refine best:', labels2[sc2[0][1]], sc2[0][0], [round(x[2],2) for x in sc2[0][2]], flush=True)
    json.dump([(b,l,k,s) for b,l,k,s,t in rows_out], open('/tmp/penopt/h3_r9_buckets.json','w'), ensure_ascii=False)
