import sys, json, time, copy
sys.path.insert(0,'runtime')
import generate_hand_policies as G
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[f['factor'] for f in h['factors']] for h in rob['hands']}
    lib=G.load_library()
    # ensure current base checkpoints in lib
    for hand in ['hand-1','hand-2','hand-4','hand-5']:
        ck=G.load_ckpt('base',hand)
        if ck and ck.get('params'): lib[('base',hand)]=ck['params']
    print('library keys:', sorted(lib.keys()), flush=True)
    cells=[('base',f'hand-{i}') for i in range(2,6)]+[('thick-base',f'hand-{i}') for i in range(1,6)]+[('thick-adj',f'hand-{i}') for i in range(1,6)]
    # target hand-1 base already done; skip
    def cand_pool(config,hand):
        pool=[]; seen=set()
        def add(p,label):
            k=json.dumps(p,sort_keys=True)
            if k in seen: return
            seen.add(k); pool.append((label,p))
        # same hand on other rows / same config other hands / hand-5 & hand-2 & hand-1 references
        for key in [(config,hand),('base',hand),('thick-base',hand),('base','hand-5'),('base','hand-2'),('base','hand-1'),('base','hand-4')]:
            if key in lib:
                add(copy.deepcopy(lib[key]), f'lib:{key[0]}:{key[1]}')
        # hold variants of the most useful library params
        for key in [('base',hand),('base','hand-5'),('base','hand-2'),('base','hand-1'),(config,hand),('thick-base',hand)]:
            if key in lib:
                for hold in (8,10,12,14,16,18,20):
                    p=copy.deepcopy(lib[key]); p['hold']=hold
                    add(p,f'{key[0]}:{key[1]}_h{hold}')
        return pool
    for config,hand in cells:
        if config=='base' and hand=='hand-2': continue
        if config=='base' and hand=='hand-5': continue
        spec=G.CFG_SPECS[config]
        _info,buckets,subs=G.seed_groups(spec['thick'])
        probe=G.strat_subset(buckets,4)
        poolc=cand_pool(config,hand)
        t0=time.time()
        with G.EvalPool(config,hand,F[hand],workers=10) as pool:
            res=pool.eval([p for _,p in poolc], seeds=probe, chunk=2)
            ranked=sorted([(G.rank_key(rows),i) for i,rows in enumerate(res)], reverse=True)
            top=[i for _,i in ranked[:4]]
            full=pool.eval([poolc[i][1] for i in top], seeds=G.SEEDS, chunk=2)
            scored=sorted([(G.rank_key(rows),poolc[i][0],poolc[i][1],rows) for i,rows in zip(top,full)], key=lambda x:x[0], reverse=True)
        key,label,p,rows=scored[0]
        passed=key[0]; summ=G.summarize(rows)
        print(f'{config}:{hand} probe_top={[(int(k[0]),round(k[1],1),poolc[i][0]) for k,i in ranked[:3]]} | BEST {label} full={summ} ({time.time()-t0:.1f}s)', flush=True)
        if passed>0:
            # save checkpoint + emit script
            raw,_t=G._base_info(config); sp=G.HERE/'policies'/G.script_name(config,hand)
            st={'config':config,'hand':hand,'script':G.script_name(config,hand),'stage':'global','params':p,
                'metrics':{'full':summ},'updatedAt':time.strftime('%Y-%m-%dT%H:%M:%S')}
            G.save_ckpt(st)
            G.emit_script(config,hand,p,summ,raw,sp); G.verify_script(sp,config,p)
            lib[(config,hand)]=p
            print(f'  SAVED {sp.name} ({len(sp.read_text())}B)', flush=True)
        else:
            print('  NO PASS; skipped', flush=True)
