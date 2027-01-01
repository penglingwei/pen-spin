import sys, json, time, copy, random
import mujoco
sys.path.insert(0,'runtime')
import generate_hand_policies as G
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[f['factor'] for f in h['factors']] for h in rob['hands']}
    hand='hand-4'; ck=G.load_ckpt('base',hand); p0=ck['params']; p0.setdefault('joint_gain',[1.0]*22); p0.setdefault('offset',[0.0]*22)
    top=[845272,845230,845303,845282,845314,845305,845274,845319,845284,845298,845255,845231]
    m,_=G.simulate.load_scene(str(G.SCENE),False); d=mujoco.MjData(m); sd={}
    for s in G.SEEDS:
        eye=G.simulate.drop(m,d,s); b,sub,r=G._bucket_sub(eye); sd[s]=sub
    targets=top[:4]
    cands=[]; meta=[]
    for s in targets:
        sub=sd[s]; b=sub//8
        for i in range(120):
            p=copy.deepcopy(p0)
            # local mutations
            if i<40:
                p['scales']=[x*(1+random.gauss(0,0.02)) for x in p['scales']]
                p['gain']=[x*(1+random.gauss(0,0.03)) for x in p['gain']]
                p['bucket_gain'][b]=[x*(1+random.gauss(0,0.04)) for x in p['bucket_gain'][b]]
                p['sub_scale'][sub]*=(1+random.gauss(0,0.05))
                p['sub_gain'][sub]=[x*(1+random.gauss(0,0.05)) for x in p['sub_gain'][sub]]
                p['phase'][sub]=random.randrange(48)
            elif i<80:
                p['joint_gain']=[x*(1+random.gauss(0,0.06)) for x in p['joint_gain']]
                p['gain']=[x*(1+random.gauss(0,0.03)) for x in p['gain']]
                p['scales']=[x*(1+random.gauss(0,0.02)) for x in p['scales']]
            else:
                p['offset']=[x+random.gauss(0,0.08) for x in p['offset']]
                p['gain']=[x*(1+random.gauss(0,0.03)) for x in p['gain']]
                p['phase'][sub]=random.randrange(48)
            cands.append(p); meta.append((s,i))
    t0=time.time()
    with G.EvalPool('base',hand,F[hand],workers=10) as pool:
        res=pool.eval_pairs([(p,[s]) for p,(s,i) in zip(cands,meta)], chunk=1)
        found=[]
        best_by_seed={}
        for (s,i),rows in zip(meta,res):
            r=rows[0]
            if r[1]: found.append((s,i,rows))
            k=(r[2], r[5] if r[5] is not None else 60.0)
            if s not in best_by_seed or k>best_by_seed[s][0]: best_by_seed[s]=(k,i,r)
        print('found passes:', [(s,i) for s,i,_ in found], f'({time.time()-t0:.1f}s)', flush=True)
        print('best per target:', {s:(round(v[0][0],1), round(v[0][1],1), v[1]) for s,v in best_by_seed.items()}, flush=True)
        # evaluate top candidates (by turns) from each target on top12 and full
        shortlist=[]
        for s,v in best_by_seed.items():
            shortlist.append(cands[v[1]])
        full=pool.eval(shortlist, seeds=G.SEEDS, chunk=2)
        for p,rows in zip(shortlist,full):
            print('  candidate full:', G.summarize(rows), 'gains', [round(x,2) for x in p['gain']], 'phase', set(p['phase']), flush=True)
            if G.summarize(rows)['passed']>0:
                json.dump(p, open('/tmp/penopt/h4_best.json','w'))
        json.dump({'cands':shortlist}, open('/tmp/penopt/h4_shortlist.json','w'))
