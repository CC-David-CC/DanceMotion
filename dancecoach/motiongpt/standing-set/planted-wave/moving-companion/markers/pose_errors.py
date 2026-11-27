"""Score the frozen camera pose estimates against the held-out render transforms."""
import json
from pathlib import Path
import numpy as np

out=Path(__file__).resolve().parent
shots=json.loads((out/'camera.json').read_text())['shots']
estimates=json.loads((out/'recovered.json').read_text())
errors=[]
for shot,est in zip(shots,estimates,strict=True):
    assert shot['tick']==est['tick']
    if est['world_to_camera_cv'] is None:
        continue
    gt=np.diag([1,-1,-1,1]) @ shot['world_to_camera']
    pred=np.array(est['world_to_camera_cv'])
    shift=np.linalg.norm(np.linalg.inv(gt)[:3,3]-np.linalg.inv(pred)[:3,3])*100
    angle=np.degrees(np.arccos(np.clip((np.trace(gt[:3,:3]@pred[:3,:3].T)-1)/2,-1,1)))
    errors.append([shift,angle])
summary=dict(total=len(shots),available=len(errors),units=['cm','degrees'])
if errors:
    for key,q in [('median',50),('p95',95),('maximum',100)]:
        summary[key]=np.percentile(errors,q,axis=0).tolist()
(out/'pose-errors.json').write_text(json.dumps(summary,indent=2)+'\n')
print(summary)
