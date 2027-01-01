import sys, json
sys.path.insert(0,'runtime')
import generate_hand_policies as G
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[f['factor'] for f in h['factors']] for h in rob['hands']}
    lib=G.load_library()
    cases=[('thick-base','hand-1',lib.get(('base','hand-1'))),
           ('thick-base','hand-2',lib.get(('base','hand-2'))),
           ('thick-adj','hand-2',lib.get(('base','hand-2')))]
    for cfg,hand,p in cases:
        if not p: print(cfg,hand,'no warm'); continue
        spec=G.CFG_SPECS[cfg]
        with G.EvalPool(cfg,hand,F[hand],workers=3) as pool:
            rows=pool.eval([p], seeds=G.SEEDS, chunk=2)[0]
        print(f'warm {cfg}:{hand} from base={G.summarize(rows)}', flush=True)
