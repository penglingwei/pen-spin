import argparse, json, sys, time
from pathlib import Path
ROOT = Path('/Users/penglingwei/Documents/heuristic-learning/pen-spin')

def entry_from_rows(rows, script):
    passed = sum(1 for r in rows if r['passed'])
    n = len(rows)
    return {
        'passed': passed, 'total': n, 'rate': round(passed / max(1, n), 4), 'script': script,
        'meanTurns': round(sum(r['turns'] for r in rows) / max(1, n), 3),
        'meanTurnsPassed': round(sum(r['turns'] for r in rows if r['passed']) / max(1, passed), 3),
        'hitCount': sum(1 for r in rows if r['hitTime'] is not None),
        'results': rows,
    }

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows', required=True)
    ap.add_argument('--hand', default='hand-1')
    ap.add_argument('--config', default='base')
    ap.add_argument('--script', default='365b-hand1.py')
    ap.add_argument('--note', default='')
    a = ap.parse_args()
    ev = json.loads(Path(a.rows).read_text())
    rows = ev['rows']
    rpath = ROOT/'data/robustness.json'
    robust = json.loads(rpath.read_text())
    hand = next(h for h in robust['hands'] if h['id'] == a.hand)
    hand['results'][a.config] = entry_from_rows(rows, a.script)
    # optional human-readable note on the cell
    if a.note:
        hand['results'][a.config]['note'] = a.note
    # recompute summary for this config
    done = [h for h in robust['hands'] if a.config in h.get('results', {})]
    rates = [h['results'][a.config]['rate'] for h in done]
    summary = robust.setdefault('summary', {})
    prev = summary.get(a.config, {})
    summary[a.config] = {
        'baseline': prev.get('baseline', {}),
        'handRates': {h['id']: h['results'][a.config]['rate'] for h in done},
        'meanRate': round(sum(rates) / len(rates), 4) if rates else 0,
        'minRate': min(rates) if rates else 0,
        'maxRate': max(rates) if rates else 0,
    }
    scheme = robust.setdefault('scheme', {})
    hs = scheme.setdefault('handScripts', {})
    hs.setdefault(a.config, {})
    if a.script != {'base': '365b.py', 'thick-base': '365b.py', 'thick-adj': '365b-thick.py'}.get(a.config, '365b.py'):
        hs[a.config][a.hand] = a.script
    elif a.hand in hs[a.config]:
        del hs[a.config][a.hand]
        if not hs[a.config]: del hs[a.config]
    tmp = rpath.with_name(rpath.name + '.tmp')
    tmp.write_text(json.dumps(robust, ensure_ascii=False, separators=(',', ':')))
    tmp.replace(rpath)
    print(f'updated robustness {a.hand}/{a.config}: {hand["results"][a.config]["passed"]}/{hand["results"][a.config]["total"]} rate={hand["results"][a.config]["rate"]}')
    # summary.json: expose handScripts on policy row
    spath = ROOT/'data/summary.json'
    summary_data = json.loads(spath.read_text())
    for p in summary_data.get('policies', []):
        if p.get('id') == a.config:
            if a.script != {'base': '365b.py', 'thick-base': '365b.py', 'thick-adj': '365b-thick.py'}.get(a.config, '365b.py'):
                p.setdefault('handScripts', {})[a.hand] = a.script
            else:
                p.get('handScripts', {}).pop(a.hand, None)
                if not p.get('handScripts'): p.pop('handScripts', None)
    tmp = spath.with_name(spath.name + '.tmp')
    tmp.write_text(json.dumps(summary_data, ensure_ascii=False, separators=(',', ':')))
    tmp.replace(spath)
    print('updated summary.json handScripts')
