import sys, json, time, copy
import numpy as np
sys.path.insert(0,'/tmp/penopt')
import gen_core as G

DELTAS=[-0.15,-0.10,-0.07,-0.04,-0.02,0.02,0.04,0.07,0.10,0.15]

def run_cell(cid, hand, workers=10, log=print):
    script,thick=G.CFG[cid]
    sub=G.strat_subset(6)
    t0=time.time()
    with G.Pool(hand, thick, script, workers=workers) as pool:
        # Stage1 k
        ks=[0.90,0.92,0.94,0.95,0.96,0.97,0.98,0.99,1.0,1.01,1.02,1.04,1.06,1.08,1.10]
        cands=[]
        for k in ks:
            p=G.default_params(); p['scales']=[k]*8; cands.append(p)
        res=pool.eval(cands, seeds=sub, chunk=2)
        ranked=sorted([(sum(1 for r in rows if r[1]), round(G.score_rows(rows),1), ks[i]) for i,rows in enumerate(res)], reverse=True)
        k=ranked[0][2]
        cur=G.default_params(); cur['scales']=[k]*8
        cur_rows=res[ks.index(k)]
        cur_sum=G.summarize(cur_rows)
        log(f'S1 {cid} {hand}: best k={k} top={ranked[:4]} | {cur_sum} ({time.time()-t0:.1f}s)')
        # Stage2 coordinate finger gains
        for sweep in range(4):
            improved=False
            for fi in range(5):
                cands=[copy.deepcopy(cur) for _ in DELTAS]
                for j,d in enumerate(DELTAS):
                    cands[j]['gain'][fi]=round(cands[j]['gain'][fi]*(1+d),6)
                res=pool.eval(cands, seeds=sub, chunk=2)
                scored=[]
                for j,rows in enumerate(res):
                    scored.append((sum(1 for r in rows if r[1]), G.score_rows(rows), j))
                best=max(scored, key=lambda x:(x[0],x[1]))
                base=(sum(1 for r in cur_rows if r[1]), G.score_rows(cur_rows))
                if (best[0],best[1]) > (base[0],base[1]):
                    cur=cands[best[2]]; cur_rows=res[best[2]]; improved=True
                    log(f'  S2 sweep{sweep} finger{G.FINGER_ORDER[fi]} x{cur["gain"][fi]:.3f}: pass={best[0]}/{len(sub)} score={best[1]:.1f} gains={[round(x,3) for x in cur["gain"]]}')
            if not improved:
                break
        sub_sum=G.summarize(cur_rows)
        full_rows=pool.eval([cur], seeds=G.SEEDS, chunk=2)[0]
        full_sum=G.summarize(full_rows)
        log(f'== {cid} {hand}: subset {sub_sum} | FULL {full_sum} | gains={[round(x,3) for x in cur["gain"]]} scales={cur["scales"][0]} ({time.time()-t0:.1f}s)')
    return cur, full_rows

if __name__=='__main__':
    cells=[('base','hand-2'),('base','hand-5')]
    out={}
    for cid,hand in cells:
        p,rows=run_cell(cid,hand)
        out[f'{cid}:{hand}']={'params':p,'rows':rows}
    json.dump(out, open('/tmp/penopt/pilot_s12.json','w'))
