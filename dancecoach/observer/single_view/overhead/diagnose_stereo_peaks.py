"""Identify the nearest projected joint to the selected wrist on missed overhead frames."""
from collections import Counter
from pathlib import Path
import json
import numpy as np

here=Path(__file__).resolve().parent
root=here.parents[2]
summary=[]
for scale,suffix in [('0.9',''),('1.1','-larger')]:
    trial=next((root/f'motiongpt/standing-set/overhead-transfer/head-relative-{scale}').glob('standing-controller-*'))
    views=json.loads((trial/'blender-views/calibration-and-joints.json').read_text())['views']
    preds=np.load(here/f'stereo-{scale}/predictions.npy')
    with np.load(here/f'overhead-stereo-peaks{suffix}-heights.npz') as h:
        misses=(h['reference_m']>0)&(h['stereo-peaks']<=0)
    stats={}
    nearest=[]
    for k,name in enumerate(('front','low-side')):
        labels=np.array(views[name]['pixels'])
        dist=np.linalg.norm(preds[misses,k,1,None,:]-labels[misses],axis=2)
        best=dist.argmin(1)
        nearest.append(best)
        stats[name]=dict(nearest_joint_counts=dict(Counter(map(str,best))),within_5_px_of_true_wrist=int((dist[:,20]<=5).sum()))
    summary.append(dict(scale=scale,misses=int(misses.sum()),both_nearest_left_elbow=int(((nearest[0]==18)&(nearest[1]==18)).sum()),views=stats))
(root/'site/6/overhead-stereo-associations.json').write_text(json.dumps(summary,indent=2)+'\n')
catalog_file=root/'site/6/events.json'
catalog=json.loads(catalog_file.read_text())
for event in catalog['events']:
    if event['id'] in ('overhead-stereo-peaks','overhead-stereo-peaks-larger'):
        row=summary[int(event['id'].endswith('-larger'))]
        event['missed_overhead_frames']=row['misses']
        event['wrist_prediction_nearest_left_elbow_in_both_views_on_misses']=row['both_nearest_left_elbow']
catalog_file.write_text(json.dumps(catalog,indent=2)+'\n')
print(summary)
