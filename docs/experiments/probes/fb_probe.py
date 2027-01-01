import sys, json
from pathlib import Path
sys.path.insert(0,'runtime')
import generate_hand_policies as G
import feedback_lab as FB
D=list(range(845742,845870)); E=list(range(845870,845998)); SAMPLE=D[:8]+E[:8]
TICKS=[10,20,30,50,80,120,200,400,800]
if __name__=='__main__':
    rob=json.load(open('data/robustness.json')); F={h['id']:[float(f['factor']) for f in h['factors']] for h in rob['hands']}
    for cfg,hid in [('base','hand-4'),('base','hand-5')]:
        p=G.params_from_script(Path('runtime/policies/generalized')/G.script_name(cfg,hid)); p.pop('fine_phase',None)
        spec={'mode':'segmented','loops':[{'params':p}],'segments':[{'start':0,'loop':0,'rot':0}],'fb_period':5,'fb_delay':5,'log_states':True}
        with FB.FBPool(cfg,hid,F[hid],workers=8) as pool:
            rows=pool.eval([spec], seeds=SAMPLE)[0]
        print(f'=== {cfg}:{hid} pass={sum(1 for r in rows if r[1])}/{len(rows)}')
        for r in rows:
            seed,passed,turns,touched,tt,ht,sp,warn,log=r
            idx={o['tick']:o for o in log}
            feats=[]
            for t in TICKS:
                o=idx.get(t)
                if o: feats.append(f't{t//5}:z{o["z"]:.2f},tilt{o["tilt"]:.2f},w{o["omega"]:.1f}')
            print(f'  {seed} {"PASS" if passed else "FAIL"} hit={ht} turns={turns:.1f} ' + ' | '.join(feats[:6]))
