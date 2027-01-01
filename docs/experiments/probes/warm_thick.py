import sys, json, time, copy
sys.path.insert(0,'runtime')
import generate_hand_policies as G
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[f['factor'] for f in h['factors']] for h in rob['hands']}
    lib=G.load_library()
    # refresh base params from checkpoints
    for hand in ['hand-1','hand-2','hand-4','hand-5']:
        ck=G.load_ckpt('base',hand)
        if ck and ck.get('params'): lib[('base',hand)]=ck['params']
    print('base lib:', sorted(k for k in lib if k[0]=='base'), flush=True)
    cells=[('thick-base',f'hand-{i}') for i in range(1,6)]+[('thick-adj',f'hand-{i}') for i in range(1,6)]
    def add(pool,seen,p,label):
        k=json.dumps(p,sort_keys=True)
        if k in seen: return
        seen.add(k); pool.append((label,p))
    for config,hand in cells:
        # skip if already done with >0
        ck=G.load_ckpt(config,hand)
        if ck and ck.get('stage')=='done' and ck.get('metrics',{}).get('full',{}).get('passed',0)>0:
            print(f'{config}:{hand} already done {ck["metrics"]["full"]}', flush=True); continue
        poolc=[]; seen=set()
        base_hand=lib.get(('base',hand))
        if base_hand: 
            add(poolc,seen,copy.deepcopy(base_hand),'base_same')
            if hand in ('hand-3','hand-4'):
                for h in (10,12,14,16,18):
                    p=copy.deepcopy(base_hand); p['hold']=h; add(poolc,seen,p,f'base_same_h{h}')
        # reference hand-5 / hand-4 / hand-2 / hand-1 with optional holds
        for ref,holds in [('hand-5',(None,10,12,14,16)),('hand-4',(None,10,12,14,16)),('hand-2',(None,10,12,14)),('hand-1',(None,10,12,14))]:
            rp=lib.get(('base',ref))
            if not rp: continue
            for h in holds:
                p=copy.deepcopy(rp)
                if h is not None: p['hold']=h
                add(poolc,seen,p,f'base_{ref}'+(f'_h{h}' if h else ''))
        # same config previous hands (thick-base -> thick-adj transfer)
        for h2 in ['hand-1','hand-2','hand-3','hand-4','hand-5']:
            if h2!=hand and (config,h2) in lib:
                add(poolc,seen,copy.deepcopy(lib[(config,h2)]),f'{config}_{h2}')
        spec=G.CFG_SPECS[config]; _info,buckets,subs=G.seed_groups(spec['thick']); probe=G.strat_subset(buckets,3)
        t0=time.time()
        with G.EvalPool(config,hand,F[hand],workers=10) as pool:
            res=pool.eval([p for _,p in poolc], seeds=probe, chunk=2)
            ranked=sorted([(G.rank_key(rows),i) for i,rows in enumerate(res)], reverse=True)
            top=[i for _,i in ranked[:3]]
            full=pool.eval([poolc[i][1] for i in top], seeds=G.SEEDS, chunk=2)
            scored=sorted([(G.rank_key(rows),poolc[i][0],poolc[i][1],rows) for i,rows in zip(top,full)], key=lambda x:x[0], reverse=True)
        key,label,p,rows=scored[0]; summ=G.summarize(rows)
        print(f'{config}:{hand} n={len(poolc)} probe_top={[(int(k[0]),round(k[1],1),poolc[i][0]) for k,i in ranked[:3]]} | BEST {label} full={summ} ({time.time()-t0:.1f}s)', flush=True)
        if key[0]>0:
            raw,_t=G._base_info(config); sp=G.HERE/'policies'/G.script_name(config,hand)
            G.save_ckpt({'config':config,'hand':hand,'script':G.script_name(config,hand),'stage':'global','params':p,'metrics':{'full':summ},'updatedAt':time.strftime('%Y-%m-%dT%H:%M:%S')})
            G.emit_script(config,hand,p,summ,raw,sp); G.verify_script(sp,config,p)
            lib[(config,hand)]=p
            print(f'  SAVED {sp.name}', flush=True)
        else:
            print('  NO PASS', flush=True)
