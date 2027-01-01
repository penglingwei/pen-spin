import sys, json, time, copy, random
import mujoco
sys.path.insert(0,'runtime')
import generate_hand_policies as G
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[f['factor'] for f in h['factors']] for h in rob['hands']}
    hand='hand-4'; ck=G.load_ckpt('base',hand); p0=ck['params']
    p0.setdefault('joint_gain',[1.0]*22); p0.setdefault('offset',[0.0]*22)
    m,_=G.simulate.load_scene(str(G.SCENE),False); d=mujoco.MjData(m); sd={}
    for s in G.SEEDS:
        eye=G.simulate.drop(m,d,s); b,sub,r=G._bucket_sub(eye); sd[s]=sub
    target=845272; sub=sd[target]; b=sub//8
    cands=[]
    def add(p,label): cands.append((p,label))
    add(copy.deepcopy(p0),'base')
    # k micro
    for dlt in [-0.02,-0.01,-0.005,-0.002,0.002,0.005,0.01,0.02]:
        p=copy.deepcopy(p0); p['scales']=[x*(1+dlt) for x in p['scales']]; add(p,f'k{dlt:+.3f}')
    # global finger gains micro
    for fi in range(5):
        for dlt in [-0.02,-0.01,-0.005,0.005,0.01,0.02]:
            p=copy.deepcopy(p0); p['gain'][fi]*=(1+dlt); add(p,f'g{fi}{dlt:+.3f}')
    # joint gains micro
    for j in range(22):
        for dlt in [-0.02,-0.01,-0.005,0.005,0.01,0.02]:
            p=copy.deepcopy(p0); p['joint_gain'][j]*=(1+dlt); add(p,f'jg{j}{dlt:+.3f}')
    # bucket gains for bucket b
    for fi in range(5):
        for dlt in [-0.02,-0.01,0.01,0.02]:
            p=copy.deepcopy(p0); p['bucket_gain'][b][fi]*=(1+dlt); add(p,f'bg{b}f{fi}{dlt:+.3f}')
    # bucket scale
    for dlt in [-0.02,-0.01,0.01,0.02]:
        p=copy.deepcopy(p0); p['scales'][b]*=(1+dlt); add(p,f'ks{b}{dlt:+.3f}')
    # sub scale/gain for target sub
    for dlt in [-0.04,-0.02,-0.01,-0.005,0.005,0.01,0.02,0.04]:
        p=copy.deepcopy(p0); p['sub_scale'][sub]*=(1+dlt); add(p,f'ss{dlt:+.3f}')
    for fi in range(5):
        for dlt in [-0.03,-0.015,0.015,0.03]:
            p=copy.deepcopy(p0); p['sub_gain'][sub][fi]*=(1+dlt); add(p,f'sg{fi}{dlt:+.3f}')
    # phase offsets for target sub
    for off in list(range(1,48)):
        p=copy.deepcopy(p0); p['phase'][sub]=off; add(p,f'ph{off}')
    # random 2-param combos
    rng=random.Random(555)
    for _ in range(600):
        p=copy.deepcopy(p0)
        for _k in range(2):
            typ=rng.randrange(6)
            if typ==0: p['scales']=[x*(1+rng.gauss(0,0.008)) for x in p['scales']]
            elif typ==1: p['gain'][rng.randrange(5)]*=(1+rng.gauss(0,0.012))
            elif typ==2: p['joint_gain'][rng.randrange(22)]*=(1+rng.gauss(0,0.012))
            elif typ==3: p['bucket_gain'][b][rng.randrange(5)]*=(1+rng.gauss(0,0.015))
            elif typ==4: p['sub_scale'][sub]*=(1+rng.gauss(0,0.02))
            else: p['phase'][sub]=rng.randrange(48)
        add(p,'rand2')
    t0=time.time()
    with G.EvalPool('base',hand,F[hand],workers=10) as pool:
        res=pool.eval_pairs([(p,[target]) for p,l in cands], chunk=1)
        ranked=[]
        passes=[]
        for i,((p,l),rows) in enumerate(zip(cands,res)):
            r=rows[0]
            key=(1 if r[1] else 0, r[2], r[5] if r[5] is not None else 60.0)
            ranked.append((key,i,l,r))
            if r[1]: passes.append(i)
        ranked.sort(key=lambda x:x[0], reverse=True)
        print(f'target {target}: {len(cands)} candidates, {len(passes)} passes ({time.time()-t0:.1f}s)', flush=True)
        print('top5:', [(l,round(k[1],1),round(k[2],1),k[0]) for k,i,l,r in ranked[:5]], flush=True)
        short=[i for i in passes] + [i for k,i,l,r in ranked[:12] if i not in passes]
        short=short[:16]
        full=pool.eval([cands[i][0] for i in short], seeds=G.SEEDS, chunk=2)
        for i,rows in zip(short,full):
            p,l=cands[i]
            print('  full', l, G.summarize(rows), 'gains',[round(x,3) for x in p['gain']],'k',round(p['scales'][0],3),'ph',p['phase'][sub], flush=True)
            if sum(1 for r in rows if r[1])>0:
                json.dump(p, open('/tmp/penopt/h4_best.json','w'))
                print('  SAVED /tmp/penopt/h4_best.json', flush=True)
        json.dump([cands[i][0] for i in short], open('/tmp/penopt/h4_short.json','w'))
