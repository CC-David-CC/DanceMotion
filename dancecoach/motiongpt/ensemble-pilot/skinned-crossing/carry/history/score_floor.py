import json
from pathlib import Path
from collections import Counter,defaultdict
here=Path(__file__).resolve().parent
def load(name):return json.loads((here/name).read_text())
results=defaultdict(lambda:defaultdict(Counter))
def key(r):return r['case'],r['tick'],tuple(r['pair'])
scored={key(r):r for r in load('scored.json')}
checks=load('ankle-checks.json')
assert set(scored)=={key(a) for a in checks}
for a in checks:
    r=scored[key(a)]
    for rule in ['geometry','floor']:
        if a[rule]:
            results[r['case']][rule][r['outcome']]+=1
            if r['age']>=3:results[r['case']][rule+'_three_frames'][r['outcome']]+=1
(here/'floor-scores.json').write_text(json.dumps(results,indent=2)+'\n')
print(json.dumps(results,indent=2))
