"""Freeze the independent ankle checks before the evaluator joins reference identities."""
import sys,json
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
root=here.parents[2]
sys.path.insert(0,str(root))
from pair_views import intersect
def read(path):return json.loads(path.read_text())
cameras={}
for case,source in [('travel','travel/inputs.json'),('orbit','crossing/dense-inputs.json')]:
    for r in read(root/source):
        cameras[case,r['tick'],r['view']]=np.array(r['K'])@np.array(r['extrinsic'])[:3]
pred={(r['case'],r['tick'],r['view']):r['poses'] for r in read(here.parent/'predictions.json')['rows']}
results=[]
for r in read(here/'frozen.json'):
    case,t=r['case'],r['tick']
    keys=[(case,t,v) for v in ('front','orbit')]
    cams=[cameras[k] for k in keys]
    errors=[];heights=[]
    for joint in (15,16):
        pixels=[pred[k][i]['points'][joint] for k,i in zip(keys,r['pair'],strict=True)]
        xyz=intersect(cams,pixels)
        if xyz is None:continue
        projections=[c@np.r_[xyz,1.] for c in cams]
        errors.append(max(float(np.linalg.norm(p[:2]/p[2]-pixel)) for p,pixel in zip(projections,pixels)))
        heights.append(float(xyz[2]))
    geometry=len(errors)==2 and max(errors)<=3
    floor=geometry and -.05<=min(heights)<=.20
    results.append(dict(case=case,tick=t,pair=r['pair'],max_errors_px=errors,ankle_heights_m=heights,geometry=geometry,floor=floor))
(here/'ankle-checks.json').write_text(json.dumps(results,indent=2)+'\n')
