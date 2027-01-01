import sys, json, time
sys.path.insert(0,'runtime')
import generate_hand_policies as G
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[f['factor'] for f in h['factors']] for h in rob['hands']}
    lib=G.load_library()
    for hand in ['hand-4','hand-3']:
        t0=time.time(); ck=G.load_ckpt('base',hand); p0=ck['params']
        _i,buckets,subs=G.seed_groups(False); probe=G.strat_subset(buckets,4)
        cands=[]; labels=[]
        base_params=[('ckpt',p0)]
        for nm in ['hand-1','hand-2','hand-5']:
            if ('base',nm) in lib: base_params.append((nm,lib[('base',nm)]))
        for nm,bp in base_params:
            for hold in [3,4,5,6,7,8,9,10,12,14,16]:
                p=json.loads(json.dumps(bp)); p['hold']=hold
                labels.append(f'{nm}_h{hold}'); cands.append(p)
        with G.EvalPool('base',hand,F[hand],workers=10) as pool:
            res=pool.eval(cands, seeds=probe, chunk=2)
            ranked=sorted([(G.rank_key(rows),i,rows) for i,rows in enumerate(res)], reverse=True)
            print(f'{hand} probe_top:', [(int(k[0]),round(k[1],1),labels[i]) for k,i,_ in ranked[:6]], f'({time.time()-t0:.1f}s)', flush=True)
            top=[i for _,i,_ in ranked[:6]]
            full=pool.eval([cands[i] for i in top], seeds=G.SEEDS)
        for i,rows in zip(top,full):
            print('  full',labels[i],G.summarize(rows),flush=True)
            if sum(1 for r in rows if r[1])>0:
                json.dump(cands[i], open(f'/tmp/penopt/hold_{hand}_{labels[i]}.json','w'))
