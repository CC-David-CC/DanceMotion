"""Score frozen full-frame ViTPose wrists in calibrated stereo at sender resolution."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'observer/single_view'))
from triangulate import reconstruct

folder=here/'raise-471-projections'
out=folder/'vitpose'
pred=out/'predictions.json'
data=json.loads(pred.read_text())
assert hashlib.sha256((out/'boxes.json').read_bytes()).hexdigest()==data['manifest_sha256']
truth=np.load(folder/'arm-projections.npz')['world_arm_xyz_m']
cases={}
for case in ('rgb','skin','rgb-wide','skin-wide'):
    views={}
    cameras={}
    for alias,name in [('front','cam-0488'),('oblique','cam-0662')]:
        capture=json.loads((folder/(case+'-samples')/name/'capture.json').read_text())
        w,h=capture['design']['resolution_px']
        cameras[alias]=dict(resolution=[480,round(h*480/w)],projection=capture['projection'],world_to_camera=capture['samples'][0]['world_to_camera'])
        views[alias]={r['tick']:r['poses'][0] for r in data['rows'] if r['case']==case and r['view']==name}
    assert len(views['front'])==28 and views['front'].keys()==views['oblique'].keys()
    rows=[]
    for frame in sorted(views['front']):
        poses={key:samples[frame] for key,samples in views.items()}
        uv={k:np.array(v['points'][10]) for k,v in poses.items()}
        xyz=reconstruct(uv,cameras)
        residuals=[]
        for k,c in cameras.items():
            clip=np.array(c['projection'])@np.array(c['world_to_camera'])@np.r_[xyz,1.]
            projected=(1+clip[:2]/clip[3]*[1,-1])*np.array(c['resolution'])/2
            residuals.append(float(np.linalg.norm(projected-uv[k])) if clip[3]>0 else None)
        score=min(p['scores'][10] for p in poses.values())
        rows.append(dict(frame=frame,min_score=score,reprojection_errors_px=residuals,
                         xyz_m=xyz.tolist(),wrist_error_cm=float(100*np.linalg.norm(xyz-truth[frame,2])),
                         supported=score>=.2 and all(r is not None and r<=3 for r in residuals)))
    def summary(group):
        err=[r['wrist_error_cm'] for r in group]
        return dict(count=len(err),median_cm=float(np.median(err)) if err else None,p95_cm=float(np.percentile(err,95)) if err else None)
    cases[case]=dict(score_only=summary([r for r in rows if r['min_score']>=.2]),
                     score_and_geometry=summary([r for r in rows if r['supported']]),frames=rows)
report=dict(prediction_sha256=hashlib.sha256(pred.read_bytes()).hexdigest(),input='Whole image as one person box',
            rule='Both COCO right wrist scores >=0.2 and both reprojection residuals <=3 sender pixels at positive depth.',cases=cases)
(out/'stereo-results.json').write_text(json.dumps(report,indent=2)+'\n')
print({k:(v['score_only'],v['score_and_geometry']) for k,v in cases.items()})
