import sys, json, time, copy
sys.path.insert(0,'runtime')
import generate_hand_policies as G
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[f['factor'] for f in h['factors']] for h in rob['hands']}
    hand='hand-4'
    ck=G.load_ckpt('base',hand); p0=ck['params']
    top12=[845272,845230,845303,845282,845314,845305,845274,845319,845284,845298,845255,845231]
    # sub per seed
    import mujoco
    m,_=G.simulate.load_scene(str(G.SCENE),False); d=mujoco.MjData(m); sd={}
    for s in G.SEEDS:
        eye=G.simulate.drop(m,d,s); b,sub,r=G._bucket_sub(eye); sd[s]=sub
    def key(rows):
        p=sum(1 for r in rows if r[1]); t=sum(r[2] for r in rows)
        return (p, t)
    with G.EvalPool('base',hand,F[hand],workers=10) as pool:
        best=copy.deepcopy(p0); best_rows=pool.eval([best], seeds=top12, chunk=2)[0]
        print('start top12', G.summarize(best_rows), key(best_rows), flush=True)
        for it in range(4):
            t0=time.time(); cands=[]; labels=[]
            def add(p,label): cands.append(p); labels.append(label)
            # global finger gains +-0.02, +-0.04; scale +-0.01..0.03
            for fi in range(5):
                for dlt in (-0.02,0.02):
                    p=copy.deepcopy(best); p['gain'][fi]*=(1+dlt); add(p,f'g{fi}{dlt:+.2f}')
            for dlt in (-0.015,0.015):
                p=copy.deepcopy(best); p['scales']=[x*(1+dlt) for x in p['scales']]; add(p,f'k{dlt:+.3f}')
            bset=sorted({sd[s]//8 for s in top12})
            for b in bset:
                for dlt in (-0.05,0.05):
                    p=copy.deepcopy(best); p['bucket_gain'][b]=[x*(1+dlt) for x in p['bucket_gain'][b]]; add(p,f'bg{b}{dlt:+.2f}')
            sset=sorted({sd[s] for s in top12})
            for sub in sset:
                for dlt in (-0.05,0.05):
                    p=copy.deepcopy(best); p['sub_scale'][sub]*=(1+dlt); add(p,f'ss{sub}{dlt:+.3f}')
                for off in [1,2,45,46,38,41]:
                    p=copy.deepcopy(best); p['phase'][sub]=off; add(p,f'ph{sub}:{off}')
            res=pool.eval(cands, seeds=top12[:8], chunk=2)
            ranked=sorted([(key(rows),i) for i,rows in enumerate(res)], reverse=True)
            cand_top=[i for _,i in ranked[:10]]
            res2=pool.eval([cands[i] for i in cand_top], seeds=top12, chunk=2)
            ranked2=sorted([(key(rows),i) for i,rows in zip(cand_top,res2)], reverse=True)
            k2,i2=ranked2[0]
            print(f'iter{it}: {len(cands)} cands, best={labels[i2]} key={k2} ({time.time()-t0:.1f}s)', flush=True)
            if k2 > key(best_rows):
                best=copy.deepcopy(cands[i2]); best_rows=res2[cand_top.index(i2)]
            else:
                # still allow phase move if equal? stop
                print('no improvement', flush=True); break
            if k2[0]>0:
                full=pool.eval([best], seeds=G.SEEDS, chunk=2)[0]
                print('  FULL', G.summarize(full), flush=True)
                if sum(1 for r in full if r[1])>0:
                    json.dump(best, open('/tmp/penopt/h4_best.json','w'))
                    break
        print('final top12', G.summarize(best_rows), 'params gains', [round(x,3) for x in best['gain']], 'k', round(best['scales'][0],3), flush=True)
        json.dump({'params':best,'top12':G.summarize(best_rows)}, open('/tmp/penopt/h4_best.json','w'))
