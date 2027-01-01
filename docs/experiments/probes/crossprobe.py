import sys, json, time
sys.path.insert(0,'runtime')
import generate_hand_policies as G
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[f['factor'] for f in h['factors']] for h in rob['hands']}
    lib=G.load_library()
    p_h1=lib[('base','hand-1')]
    p_h2=G.load_ckpt('base','hand-2')['params']
    cands=[('h1',p_h1),('h2',p_h2)]
    for name,p in cands:
        for hand in ['hand-3','hand-4']:
            t0=time.time()
            with G.EvalPool('base',hand,F[hand],workers=10) as pool:
                rows=pool.eval([p], seeds=G.SEEDS, chunk=2)[0]
            top=sorted(rows, key=lambda r:r[2], reverse=True)[:5]
            print(f'{name} on {hand}: {G.summarize(rows)} top seeds={[(r[0],round(r[2],1),r[1]) for r in top]} ({time.time()-t0:.1f}s)', flush=True)
