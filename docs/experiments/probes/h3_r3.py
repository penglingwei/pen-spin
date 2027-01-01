import sys, json, time, random, runpy
import numpy as np
sys.path.insert(0,'runtime')
import generate_hand_policies as G
if __name__=='__main__':
    rob=json.loads((G.ROOT/'data'/'robustness.json').read_text())
    F={h['id']:[float(f['factor']) for f in h['factors']] for h in rob['hands']}
    hand='hand-3'; rng=random.Random(3030)
    raw0,P0=G._base_info('base'); P0=np.array(P0)
    base_loop=np.array([P0[p] for p in range(8) for _ in range(6)])  # 48x22
    # hand-5 adapted loop for sub31, uniform hold6
    ns=runpy.run_path(str(G.HERE/'policies'/'365b-hand5.py')); POS=np.array(ns['_POSES'])
    h5_loop=np.array([POS[31][k] for k in range(8) for _ in range(6)])
    fg=[(0,4),(4,9),(9,13),(13,17),(17,22)]
    def shift_loop(loop, shifts):
        out=loop.copy()
        for (a,b),s in zip(fg,shifts):
            if s: out[:,a:b]=np.roll(loop[:,a:b], -s, axis=0)
        return out
    def mk(loop):
        return {'hold':6,'scales':[1.0]*8,'gain':[1.0]*5,'bucket_gain':[[1.0]*5 for _ in range(8)],
                'sub_gain':[[1.0]*5 for _ in range(64)],'sub_scale':[1.0]*64,'phase':[0]*64,
                'loop_override':loop.round(6).tolist()}
    cands=[]; labels=[]
    shifts_grid=[0,3,6,9,12,18,24,30,36,42]
    # random per-finger shifts
    for i in range(360):
        sh=[rng.choice(shifts_grid) for _ in range(5)]
        cands.append(mk(shift_loop(base_loop,sh))); labels.append('nom_sh_'+'_'.join(map(str,sh)))
    # structured: one/two fingers shifted
    for fi in range(5):
        for s in shifts_grid[1:]:
            sh=[0]*5; sh[fi]=s
            cands.append(mk(shift_loop(base_loop,sh))); labels.append(f'nom_one{fi}_{s}')
    # hand-5 base random shifts
    for i in range(140):
        sh=[rng.choice(shifts_grid) for _ in range(5)]
        cands.append(mk(shift_loop(h5_loop,sh))); labels.append('h5_sh_'+'_'.join(map(str,sh)))
    print('candidates',len(cands),flush=True)
    t0=time.time(); seeds=[845232,845318,845235,845266,845245,845355,845286,845260]
    with G.EvalPool('base',hand,F[hand],workers=10) as pool:
        res=pool.eval(cands, seeds=[845232], chunk=2)
        ranked=sorted([(rows[0][2], rows[0][3] or 0, i) for i,rows in enumerate(res)], reverse=True)
        print('seed845232 top:', [(round(a,2),round(b,2),labels[i]) for a,b,i in ranked[:12]], f'({time.time()-t0:.1f}s)',flush=True)
        top=[i for _,_,i in ranked[:16]]
        pres=pool.eval([cands[i] for i in top], seeds=seeds, chunk=2)
        pr=sorted([(G.rank_key(rows),i,rows) for i,rows in zip(top,pres)], key=lambda x:x[0], reverse=True)
        print('8-seed top:', [(int(k[0]),round(k[1],1),labels[i]) for k,i,_ in pr[:8]],flush=True)
        for k,i,rows in pr[:4]:
            print('  turns:', [round(r[2],2) for r in rows], labels[i], flush=True)
