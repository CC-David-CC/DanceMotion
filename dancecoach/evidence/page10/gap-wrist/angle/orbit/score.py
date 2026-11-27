import hashlib
import json
from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent
root=here.parents[4]
protocol=json.loads((here/'protocol.json').read_text())
inputs=json.loads((here/'observer.json').read_text())['inputs']
scores={}
for seed in protocol['seeds']:
    motion=root/f'motiongpt/standing-set/candidates/right-wave-261125{seed}/standing-controller-50hz-d450/motion.npz'
    camera=json.loads((here/str(seed)/'cameras.json').read_text())
    assert camera['motion_sha256']==hashlib.sha256(motion.read_bytes()).hexdigest()
    with np.load(motion) as m:
        wrist=m['positions_y_up'][:,21][:,[0,2,1]]*[1,-1,1]
        np.testing.assert_allclose(m['time_s'],camera['time_s'])
    for shirt in protocol['shirt_rgb']:
        path=here/str(seed)/shirt/'decisions.json'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==inputs[f'{seed}_{shirt}']['decisions_sha256']
        rows=json.loads(path.read_text())
        for row in rows:
            row['error_cm']=100*np.linalg.norm(wrist[row['tick']]-row['world_m']) if 'world_m' in row else None
        for method in ('kernel','lite','hybrid'):
            for rate in ([50,5] if method=='kernel' else [5]):
                group=[r for r in rows if r['method']==method and r['tick']%(50//rate)==0]
                for rule in protocol['rules']:
                    accepted=[r for r in group if rule['name'] in r['accepted']]
                    errors=[r['error_cm'] for r in accepted]
                    good=sum(e<=10 for e in errors)
                    scores[f"{seed}/{shirt}/{method}/{rate}/{rule['name']}"]=dict(samples=len(group),reported=len(errors),
                        within_10cm=int(good),mean_cm=float(np.mean(errors)) if errors else None,
                        p95_cm=float(np.percentile(errors,95)) if errors else None,
                        passed=bool(len(errors)>=.25*len(group) and good>=.9*len(errors)))
        (path.parent/'scored.json').write_text(json.dumps(rows,separators=(',',':'))+'\n')
(here/'results.json').write_text(json.dumps(scores,indent=2)+'\n')
for m in ('kernel','lite','hybrid'):
    for rule in protocol['rules']:
        rows=[r for k,r in scores.items() if k.endswith('/'+m+'/5/'+rule['name'])]
        print(m,rule['name'],[(r['within_10cm'],r['reported'],r['samples']) for r in rows])
