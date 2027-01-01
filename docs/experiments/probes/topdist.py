import sys, json
sys.path.insert(0,'runtime')
import generate_hand_policies as G
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[f['factor'] for f in h['factors']] for h in rob['hands']}
    for hand in ['hand-3','hand-4']:
        ck=G.load_ckpt('base',hand); p=ck['params']
        with G.EvalPool('base',hand,F[hand],workers=10) as pool:
            rows=pool.eval([p], seeds=G.SEEDS, chunk=2)[0]
        top=sorted(rows, key=lambda r:r[2], reverse=True)[:12]
        print(hand, G.summarize(rows), 'gains', [round(x,2) for x in p['gain']], 'k', round(p['scales'][0],2))
        print('  top:', [(r[0], round(r[2],1), r[5]) for r in top])
