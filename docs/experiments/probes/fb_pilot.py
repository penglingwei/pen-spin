import sys, json, time
from pathlib import Path
sys.path.insert(0,'runtime')
import generate_hand_policies as G
import feedback_lab as FB
D=list(range(845742,845870)); E=list(range(845870,845998)); SAMPLE=D[:16]+E[:16]
ORD1=[0,6,12,18,24,30,36,42]
ORD2=[0,12,6,18,24,36,30,42]
def make_spec(p, order, th, after=5, dwell=10, fb=5, loops_extra=None):
    targets=[{'loop':0,'rot':o} for o in order]
    return {'mode':'risk_switch','loops':[{'params':p}],'targets':targets,'th':th,'after':after,'dwell':dwell,'fb_period':fb,'fb_delay':5,'require_touched':True}
if __name__=='__main__':
    rob=json.load(open('data/robustness.json')); F={h['id']:[float(f['factor']) for f in h['factors']] for h in rob['hands']}
    for cfg,hid,srcdir in [('base','hand-4','generalized'),('base','hand-5','meta-generalized')]:
        p=G.params_from_script(Path('runtime/policies')/srcdir/G.script_name(cfg,hid)); p.pop('fine_phase',None)
        specs=[('baseline',{'mode':'segmented','loops':[{'params':p}],'segments':[{'start':0,'loop':0,'rot':0}]})]
        specs += [
          ('tilt.45_d10', make_spec(p,ORD1,{'tilt':0.45},dwell=10)),
          ('tilt.45_d25', make_spec(p,ORD1,{'tilt':0.45},dwell=25)),
          ('tilt.30_d10', make_spec(p,ORD1,{'tilt':0.30},dwell=10)),
          ('tilt.60_d10', make_spec(p,ORD1,{'tilt':0.60},after=10,dwell=10)),
          ('ord2_t.45', make_spec(p,ORD2,{'tilt':0.45},dwell=10)),
        ]
        t0=time.time()
        with FB.FBPool(cfg,hid,F[hid],workers=10) as pool:
            for name,spec in specs:
                rows=pool.eval([spec], seeds=SAMPLE)[0]
                ps=sum(1 for r in rows if r[1])
                print(f'{cfg}:{hid} {name}: {ps}/{len(SAMPLE)} ({ps/len(SAMPLE)*100:.1f}%) [{time.time()-t0:.0f}s]', flush=True)
