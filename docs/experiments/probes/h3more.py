import sys, json, time, random, itertools
import numpy as np
sys.path.insert(0,'runtime')
import generate_hand_policies as G
def encode(P):
    return ''.join(chr((round(float(P[p][j])/0.014)+101)%226) for j in range(22) for p in range(8))
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[float(f['factor']) for f in h['factors']] for h in rob['hands']}
    lib=G.load_library(); hand='hand-3'; _i,buckets,subs=G.seed_groups(False); probe=G.strat_subset(buckets,2)
    h5=list(lib[('base','hand-5')]['gain']); h2=list(lib[('base','hand-2')]['gain']); h1=list(lib[('base','hand-1')]['gain']); h4=list(lib[('base','hand-4')]['gain'])
    gsets=[('id',[1.0]*5),('h1',h1),('h2',h2),('h4',h4),('h5',h5)]
    cands=[]; labels=[]
    # A: freeze grid (finger gain 0, 1, 1.5)
    for gv in itertools.product([0.0,1.0,1.5], repeat=5):
        for hold in (6,12,16):
            p=G.default_params(); p['hold']=hold; p['holds']=[hold]*8; p['scales']=[0.97]*8; p['gain']=list(gv)
            cands.append(p); labels.append('freeze_'+''.join(str(int(x)) for x in gv)+f'_h{hold}')
    # B: per-pose holds random
    rng=random.Random(5150)
    for i in range(260):
        p=G.default_params(); p['holds']=[rng.choice([2,3,4,5,6,8,10,12,14,16]) for _ in range(8)]
        p['hold']=p['holds'][0]; p['scales']=[rng.choice([0.94,0.97,1.0,1.03,1.06])]*8
        gn,g=rng.choice(gsets); p['gain']=list(g)
        if rng.random()<0.4: p['offset']=[rng.gauss(0,0.15) for _ in range(22)]
        cands.append(p); labels.append(f'pholds{i}_{gn}')
    # C: Pik_tip table
    Pik=np.load('/tmp/penopt/Pik_tip_hand3.npy'); raw=encode(Pik); text="for c in'"+raw+"'[int"
    tcands=[]; tlabels=[]
    for k in [0.94,0.97,1.0,1.03,1.06]:
        for hold in (6,10,12,14,16):
            for gn,g in gsets[:4]:
                p=G.default_params(); p['hold']=hold; p['holds']=[hold]*8; p['scales']=[k]*8; p['gain']=list(g)
                tcands.append(p); tlabels.append(f'iktip_h{hold}_k{k}_{gn}')
    t0=time.time()
    with G.EvalPool('base',hand,F[hand],workers=3) as pool:
        res=pool.eval(cands, seeds=probe, chunk=2)
        ranked=sorted([(G.rank_key(rows),i) for i,rows in enumerate(res)], reverse=True)
        print('A/B probe_top:', [(int(k[0]),round(k[1],1),labels[i]) for k,i in ranked[:8]], f'({time.time()-t0:.1f}s)', flush=True)
        top=[i for _,i in ranked[:6]]
        full=pool.eval([cands[i] for i in top], seeds=G.SEEDS)
        for i,rows in zip(top,full):
            s=G.summarize(rows); print('  full',labels[i],s,flush=True)
            if s['passed']>0: json.dump(cands[i], open(f'/tmp/penopt/h3more_{labels[i]}.json','w'))
    with G.EvalPool('base',hand,F[hand],workers=3,table_text=text) as pool:
        res=pool.eval(tcands, seeds=probe, chunk=2)
        ranked=sorted([(G.rank_key(rows),i) for i,rows in enumerate(res)], reverse=True)
        print('ik_tip probe_top:', [(int(k[0]),round(k[1],1),tlabels[i]) for k,i in ranked[:8]], f'({time.time()-t0:.1f}s)', flush=True)
        top=[i for _,i in ranked[:5]]
        full=pool.eval([tcands[i] for i in top], seeds=G.SEEDS)
        for i,rows in zip(top,full):
            s=G.summarize(rows); print('  ik_tip full',tlabels[i],s,flush=True)
            if s['passed']>0: json.dump({'table':raw,'params':tcands[i]}, open(f'/tmp/penopt/h3more_ik_{tlabels[i]}.json','w'))
