"""Evaluate frozen ankle predictions on known cameras against the withheld ankle trajectories."""
import argparse
import json
import numpy as np
from stereo_ankles import triangulate
from score import here, digest

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--skinned',action='store_true')
parser.add_argument('--tracked',action='store_true')
parser.add_argument('--trained',action='store_true')
parser.add_argument('--scale',choices=('0.85','1','1.15'),default='1')
args=parser.parse_args()
prefix='tracked-' if args.tracked else 'trained-' if args.trained else 'skinned-' if args.skinned else ''
if args.scale!='1':
    prefix=f'scale-{args.scale}-'+prefix
prediction=here/(prefix+'recovery-ankle-predictions.json')
data=json.loads(prediction.read_text())
group={(r['stream'],r['frame']):r['ankles'] for r in data['records']}
result=[]
for stance,streams in [('left','AB'),('right','CD')]:
    folder=here/f'balance-{stance}-{args.scale}-views'
    cal=json.loads((folder/'blender-views/calibration-and-joints.json').read_text())['views']
    views=[cal[k] for k in ('front','oblique')]
    matrices=[np.array(v['projection'])@np.array(v['world_to_camera']) for v in views]
    with np.load(folder/'motion.npz') as a:
        truth=a['positions_y_up'][:,7:9,1]
        xyz=a['positions_y_up'][:,7:9][:,:,[0,2,1]]*[1,-1,1]
    ids=range(1,len(truth)+1,10)
    details=[]
    for frame in ids:
        points=[group[(view,frame)] for view in streams]
        observed=[triangulate([p[j] for p in points],matrices) for j in (0,1)]
        for j in (0,1):
            precise=triangulate([v['pixels'][frame-1][7+j] for v in views],matrices)
            np.testing.assert_allclose(precise,xyz[frame-1,j],atol=1e-5)
        actual=float(truth[frame-1,1]-truth[frame-1,0])
        dz=float(observed[1][2]-observed[0][2]) if all(p is not None for p in observed) else None
        details.append(dict(frame=frame,reference_right_minus_left_m=actual,estimate_m=dz,
                            both_ankles_per_view=[all(q is not None for q in p) for p in points]))
    accepted=[r for r in details if r['estimate_m'] is not None]
    def classify(v):
        return int(v>.03)-int(v<-.03)
    result.append(dict(stance=stance,total=len(details),both_ankles_per_view=np.sum(
        [r['both_ankles_per_view'] for r in details],axis=0).tolist(),accepted=len(accepted),
        correct_height_categories=sum(classify(r['reference_right_minus_left_m'])==classify(r['estimate_m']) for r in accepted),
        mae_m=float(np.mean([abs(r['reference_right_minus_left_m']-r['estimate_m']) for r in accepted])) if accepted else None,
        records=details))
(here/(prefix+'recovery-rgb-evaluation.json')).write_text(json.dumps(dict(predictions_sha256=digest(prediction),
    method='Triangulate each ankle with supplied exact fixed-camera calibration. Require both views, positive depth and <=6 px reprojection error in each. Classify signed ankle-height difference above +3 cm, below -3 cm or in between. Image observations do not measure contact force.',trials=result),indent=2)+'\n')
