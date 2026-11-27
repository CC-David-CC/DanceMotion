"""Track a supplied wrist patch without later corrections and score its stereo trajectory."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'observer/single_view'))
from triangulate import reconstruct
from wrist_patch import track

folder = here/'raise-471-projections'
views = ('cam-0488','cam-0662')
case = 'rgb-50hz'
baseline = json.loads((folder/'corrected-flow.json').read_text())['observations'][case]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--adaptive',action='store_true',help='Update the patch by 10% after a successful match.')
adaptive = parser.parse_args().adaptive
prefix = 'wrist-patch-adaptive' if adaptive else 'wrist-patch'
cv2.setNumThreads(2)

pred = {}
cameras = {}
for view in views:
    images = folder/(case+'-samples')/view
    capture = json.loads((images/'capture.json').read_text())
    w,h = capture['design']['resolution_px']
    cameras[view] = dict(resolution=[480,round(480*h/w)],projection=capture['projection'],
                         world_to_camera=capture['samples'][0]['world_to_camera'])
    files = [images/Path(s['filename']).with_suffix('.jpg') for s in capture['samples']]
    assert [s['frame'] for s in capture['samples']]==list(range(1,271))
    pred[view] = track(files,baseline[view][0]['xy'],adaptive)
frozen = folder/(prefix+'.json')
frozen.write_text(json.dumps(dict(opencv=cv2.__version__,patch_width_px=13,search_radius_px=18,
                                 minimum_correlation=.65,patch_update_fraction=.1 if adaptive else 0.,observations=pred),indent=2)+'\n')

truth = np.load(folder/'arm-projections.npz')['world_arm_xyz_m'][:,2]
control = json.loads((folder/'corrected-flow-scores.json').read_text())['cases'][case]
rows = []
for i in range(1,min(map(len,pred.values()))):
    uv = {k:np.array(pred[k][i]['xy']) for k in views}
    xyz = reconstruct(dict(front=uv[views[0]],oblique=uv[views[1]]),
                      dict(front=cameras[views[0]],oblique=cameras[views[1]]))
    residuals = []
    for k,c in cameras.items():
        clip = np.array(c['projection']) @ c['world_to_camera'] @ np.r_[xyz,1.]
        xy = (1+clip[:2]/clip[3]*[1,-1])*np.array(c['resolution'])/2
        residuals.append(float(np.linalg.norm(xy-uv[k])) if clip[3]>0 else None)
    rows.append(dict(frame=i,reprojection_px=residuals,xyz_m=xyz.tolist(),
                     error_cm=float(100*np.linalg.norm(xyz-truth[i])),
                     accepted=all(r is not None and r<=3 for r in residuals)))
def summarize(rows):
    kept=[r for r in rows if r['accepted']]
    return dict(accepted=len(kept),within_5cm=sum(r['error_cm']<=5 for r in kept),
                median_cm=float(np.median([r['error_cm'] for r in kept])) if kept else None,
                peak=next((r for r in kept if r['frame']==145),None))
report=dict(frozen_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest(),heldout_frames=269,
            baseline=summarize(control['rows']),patch=summarize(rows),rows=rows)
(folder/(prefix+'-scores.json')).write_text(json.dumps(report,indent=2)+'\n')
print(report['baseline'],report['patch'],{k:len(v) for k,v in pred.items()})
