import sys, json
from pathlib import Path
sys.path.insert(0,'runtime')
import generate_hand_policies as G
D=list(range(845742,845870)); E=list(range(845870,845998)); DE=D+E
if __name__=='__main__':
    rob=json.load(open('data/robustness.json')); F={h['id']:[float(f['factor']) for f in h['factors']] for h in rob['hands']}
    for cfg,hid in [('base','hand-4'),('thick-adj','hand-4'),('base','hand-5')]:
        p=G.params_from_script(Path('runtime/policies/generalized')/G.script_name(cfg,hid)); p.pop('fine_phase',None)
        with G.EvalPool(cfg,hid,F[hid],workers=10) as pool:
            rows=pool.eval([p], seeds=DE)[0]
        passed=[r for r in rows if r[1]]; fail=[r for r in rows if not r[1]]
        print(f'=== {cfg}:{hid} hold={p.get("hold")} passed={len(passed)}/{len(rows)}')
        for label,rs in [('pass',passed),('fail',fail)]:
            if not rs: continue
            touched=sum(1 for r in rs if r[3]); tt=[r[4] for r in rs if r[4] is not None]; ht=[r[5] for r in rs if r[5] is not None]; tr=[r[2] for r in rs]
            def q(v):
                if not v: return None
                v=sorted(v); n=len(v); return f'{v[0]:.2f}/{v[n//2]:.2f}/{v[-1]:.2f}'
            print(f'  {label}: n={len(rs)} touched={touched} touchTime(min/med/max)={q(tt)} hitTime(min/med/max)={q(ht)} turns(min/med/max)={q(tr)}')
            buckets={'<0.2':0,'0.2-0.5':0,'0.5-1':0,'1-3':0,'3-10':0,'>10':0,'none':0}
            for r in rs:
                h=r[5]
                if h is None: buckets['none']+=1
                elif h<0.2: buckets['<0.2']+=1
                elif h<0.5: buckets['0.2-0.5']+=1
                elif h<1: buckets['0.5-1']+=1
                elif h<3: buckets['1-3']+=1
                elif h<10: buckets['3-10']+=1
                else: buckets['>10']+=1
            print('    hitTime', buckets)
