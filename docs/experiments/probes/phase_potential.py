import sys, json, time
sys.path.insert(0,'runtime')
import generate_hand_policies as G
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[float(f['factor']) for f in h['factors']] for h in rob['hands']}
    cells=[('base','hand-4'),('thick-adj','hand-4'),('thick-base','hand-4'),('base','hand-2'),('thick-base','hand-1'),('thick-base','hand-5')]
    offs=[0,6,12,18,24,30,36,42]
    for cfg,hid in cells:
        ck=json.load(open(f'data/hand-policies/{cfg}__{hid}.json')); base=ck['params']
        cands=[]
        for t in offs:
            p=json.loads(json.dumps(base)); p['phase']=[t]*64
            cands.append(p)
        t0=time.time()
        with G.EvalPool(cfg,hid,F[hid],workers=10) as pool:
            res=pool.eval(cands, seeds=G.SEEDS, chunk=2)
        union=set(); peroff=[]; max_turns=0
        for t,rows in zip(offs,res):
            ps=[r[0] for r in rows if r[1]]
            peroff.append((t,len(ps)))
            union.update(ps)
            max_turns=max(max_turns,max(r[2] for r in rows))
        print(f'{cfg}:{hid} union_pass={len(union)}/128 per_off={peroff} max_turns={max_turns:.2f} ({time.time()-t0:.1f}s)',flush=True)
