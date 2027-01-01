import sys, json
from pathlib import Path
sys.path.insert(0,'runtime')
import generate_hand_policies as G
import feedback_lab as FB
if __name__=='__main__':
    rob=json.load(open('data/robustness.json')); F={h['id']:[float(f['factor']) for f in h['factors']] for h in rob['hands']}
    seeds=[845742,845743,845744,845745,845746,845747,845748,845749,845870,845871,845872,845873,845874,845875,845876,845877]
    for cfg,hid in [('base','hand-4'),('base','hand-5')]:
        p=G.params_from_script(Path('runtime/policies/generalized')/G.script_name(cfg,hid)); p.pop('fine_phase',None)
        with G.EvalPool(cfg,hid,F[hid],workers=8) as pool:
            rows=pool.eval([p], seeds=seeds)[0]
        base_pass=sum(1 for r in rows if r[1]); base_turn=sum(r[2] for r in rows)
        spec={'mode':'segmented','loops':[{'params':p}],'segments':[{'start':0,'loop':0,'rot':0}]}
        with FB.FBPool(cfg,hid,F[hid],workers=8) as pool:
            fbrows=pool.eval([spec], seeds=seeds)[0]
        fb_pass=sum(1 for r in fbrows if r[1]); fb_turn=sum(r[2] for r in fbrows)
        print(cfg,hid,'open-loop pass',base_pass,'turns',round(base_turn,2),'| fb baseline pass',fb_pass,'turns',round(fb_turn,2))
        for a,b in zip(rows,fbrows):
            if (a[1],a[2])!=(b[1],b[2]): print('  DIFF seed',a[0],a[1:4],b[1:4])
