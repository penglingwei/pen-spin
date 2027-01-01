import sys, json, time
sys.path.insert(0,'runtime')
import generate_hand_policies as G
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[f['factor'] for f in h['factors']] for h in rob['hands']}
    for hand in ['hand-4','hand-3']:
        t0=time.time()
        ck=G.load_ckpt('base',hand); p0=ck['params']
        _info,buckets,subs=G.seed_groups(False)
        seed_sub={s:(b*8+0) for s in []}
        # compute sub per seed via eye
        import mujoco
        m,_=G.simulate.load_scene(str(G.SCENE),False); d=mujoco.MjData(m)
        sd={}
        for s in G.SEEDS:
            eye=G.simulate.drop(m,d,s); b,sub,r=G._bucket_sub(eye); sd[s]=sub
        with G.EvalPool('base',hand,F[hand],workers=10) as pool:
            rows=pool.eval([p0], seeds=G.SEEDS, chunk=2)[0]
            top=[r[0] for r in sorted(rows, key=lambda r:r[2], reverse=True)[:16]]
            print(f'{hand}: top seeds {top}', flush=True)
            cands=[]; meta=[]
            for s in top:
                for off in range(48):
                    p=json.loads(json.dumps(p0)); p['phase'][sd[s]]=off
                    cands.append(p); meta.append((s,off,sd[s]))
            res=pool.eval_pairs([(p,[s]) for p,(s,off,sub) in zip(cands,meta)], chunk=1)
        passes={}
        for (s,off,sub),rr in zip(meta,res):
            r=rr[0]
            if r[1]:
                passes.setdefault(sub,[]).append((s,off,r[2]))
        print(f'{hand}: pass offsets by sub: {passes}', flush=True)
        # also report offsets that maximize turns for each top seed
        best={}
        for (s,off,sub),rr in zip(meta,res):
            r=rr[0]
            if s not in best or r[2]>best[s][0]: best[s]=(r[2],off,r[1])
        print(f'{hand}: best per top seed (turns,off,pass):', {s:(round(v[0],1),v[1],v[2]) for s,v in sorted(best.items())}, flush=True)
        json.dump({'passes':{str(k):v for k,v in passes.items()},'best':{str(k):v for k,v in best.items()}}, open(f'/tmp/penopt/nearmiss_{hand}.json','w'))
        print(f'{hand} done {time.time()-t0:.1f}s', flush=True)
