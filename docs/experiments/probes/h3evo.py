import sys, json, time, random, math, copy
sys.path.insert(0,'runtime')
import generate_hand_policies as G
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[float(f['factor']) for f in h['factors']] for h in rob['hands']}
    lib=G.load_library(); hand='hand-3'; _i,buckets,subs=G.seed_groups(False); probe=G.strat_subset(buckets,3)
    refs=[('id',[1.0]*5)]
    for nm in ['hand-1','hand-2','hand-4','hand-5']:
        if ('base',nm) in lib: refs.append((nm,list(lib[('base',nm)]['gain'])))
    rng=random.Random(20261231)
    def fresh_random():
        p=G.default_params()
        p['hold']=rng.choice([2,3,4,5,6,8,10,12,14,16,20,24])
        p['holds']=[rng.choice([2,3,4,5,6,8,10,12,14,16]) for _ in range(8)]
        p['scales']=[rng.uniform(0.82,1.18)]*8
        if rng.random()<0.6:
            _,g=rng.choice(refs); p['gain']=[x*rng.choice([0.5,0.75,1.0,1.25,1.5,2.0]) for x in g]
        else:
            p['gain']=[rng.choice([0.0,0.5,1.0,1.5,2.0,2.5]) for _ in range(5)]
        if rng.random()<0.5:
            p['offset']=[rng.gauss(0,0.15) for _ in range(22)]
        if rng.random()<0.4:
            p['joint_gain']=[1.0+rng.gauss(0,0.12) for _ in range(22)]
        if rng.random()<0.5:
            for s in rng.sample(range(64), rng.choice([1,2,4,8])):
                p['phase'][s]=rng.randrange(48)
        return p
    def mutate(p0):
        p=copy.deepcopy(p0)
        for _ in range(rng.choice([1,1,2,2,3])):
            op=rng.randrange(11)
            if op==0:
                f=1+rng.gauss(0,0.04); p['scales']=[x*f for x in p['scales']]
            elif op==1:
                fi=rng.randrange(5); p['gain'][fi]*=(1+rng.gauss(0,0.08))
            elif op==2:
                fi=rng.randrange(5); p['gain'][fi]=-p['gain'][fi]
            elif op==3:
                fi=rng.randrange(5); p['gain'][fi]=rng.choice([0.0,0.5,1.0,1.5,2.0])
            elif op==4:
                j=rng.randrange(22); p['joint_gain'][j]*=(1+rng.gauss(0,0.10))
            elif op==5:
                j=rng.randrange(22); p['offset'][j]+=rng.gauss(0,0.12)
            elif op==6:
                k=rng.randrange(8); p['holds'][k]=max(1,min(16,p['holds'][k]+rng.choice([-2,-1,1,2])))
            elif op==7:
                p['holds']=[rng.choice([2,3,4,5,6,8,10,12]) for _ in range(8)]
            elif op==8:
                p['phase'][rng.randrange(64)]=rng.randrange(48)
            elif op==9:
                if 'loop_override' not in p:
                    P0=G._base_info('base')[1]; T=48
                    base=P0.mean(axis=0) if rng.random()<0.7 else P0[rng.randrange(8)]
                    loop=[]
                    f=rng.choice([1,2,3]); A=rng.uniform(0.1,0.9); phi=rng.uniform(0,6.28)
                    for t in range(T):
                        row=base+rng.uniform(-0.1,0.1)*0+ (A*math.sin(2*math.pi*f*t/T+phi))
                        loop.append(row.copy())
                    p['loop_override']=loop
            else:
                # perturb k and a gain
                f=1+rng.gauss(0,0.03); p['scales']=[x*f for x in p['scales']]
                fi=rng.randrange(5); p['gain'][fi]*=(1+rng.gauss(0,0.1))
        return p
    def fit(rows):
        passes=sum(1 for r in rows if r[1])
        turns=sorted((r[2] for r in rows), reverse=True)
        return (passes, round(sum(turns[:5]),2), round(G.score_rows(rows),1), round(turns[0],2) if turns else 0)
    pop=[fresh_random() for _ in range(48)]
    # seed population with known good-ish configs
    for nm,g in refs[1:]:
        for hold in (6,10,12,14,16):
            p=G.default_params(); p['gain']=list(g); p['hold']=hold; p['holds']=[hold]*8; p['scales']=[0.97]*8
            pop.append(p)
    best_ever=None; t0=time.time(); rounds=18
    with G.EvalPool('base',hand,F[hand],workers=10) as pool:
        for rd in range(rounds):
            res=pool.eval(pop, seeds=probe, chunk=2)
            scored=sorted([(fit(rows),i,rows) for i,rows in enumerate(res)], reverse=True)
            if best_ever is None or scored[0][0]>best_ever[0]: best_ever=(scored[0][0],copy.deepcopy(pop[scored[0][1]]),scored[0][2])
            print(f'round {rd}: best={scored[0][0]} second={scored[1][0]} (pop {len(pop)}), elapsed {time.time()-t0:.1f}s', flush=True)
            if scored[0][0][0]>0:
                # evaluate top few on full 128
                top=[pop[i] for _,i,_ in scored[:6]]
                full=pool.eval(top, seeds=G.SEEDS, chunk=2)
                f_scored=sorted([(fit(rows),rows) for rows in full], reverse=True)
                print('  FULL:', [f[0] for f in f_scored], flush=True)
                if f_scored[0][0][0]>0:
                    json.dump(pop[scored[0][1]], open('/tmp/penopt/h3evo_best.json','w'))
                    print('  *** PASS FOUND ***', flush=True); break
            # evolve
            elite=[copy.deepcopy(pop[i]) for _,i,_ in scored[:10]]
            newpop=[]
            while len(newpop)<64:
                if rng.random()<0.25:
                    newpop.append(fresh_random())
                else:
                    par=copy.deepcopy(rng.choice(elite))
                    newpop.append(mutate(par))
            pop=elite[:8]+newpop[:56]
            if rd==rounds-1 or time.time()-t0>900:
                break
        json.dump(copy.deepcopy(best_ever[1]), open('/tmp/penopt/h3evo_best.json','w'))
        print('best_ever', best_ever[0], 'saved /tmp/penopt/h3evo_best.json', flush=True)
