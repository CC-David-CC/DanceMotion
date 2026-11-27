"""Hold training frames, body sizes, and patch count fixed while varying shirt color."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np

here=Path(__file__).resolve().parent
root=here.parents[1]
sys.path[:0]=[str(root/'observer/live-pose'),str(root/'observer/single_view')]
from benchmark import source_id
from guided_front import predict
from refine_arm_reach import fundamental
from shirt_observer import sha,decode,observe
from triangulate import reconstruct

cv2.setNumThreads(2)
cfg=json.loads((here/'raise-crop-results.json').read_text())['trials']
paths={k:root/v['calibration'] for k,v in cfg.items()}
ids={k:source_id(v.parents[2]) for k,v in paths.items()}
assert ids['seed471'] not in (ids['0.9'],ids['1.1'])
blue=[root/'site/10/raise-right-two-views.mp4',here/'raise-right-larger-two-views.mp4']
banks={name:[[],[],[]] for name in ('blue_only','mixed')}
files={}
for i,(size,base) in enumerate(zip(('0.9','1.1'),blue)):
    assert sha(base)==cfg[size]['video_sha256']
    red=here/f'raise-{size}-red.mp4'
    files[red.name]=sha(red)
    clips=[decode(p,'gray','crop=320:320:0:0',320) for p in (base,red)]
    labels=np.asarray(json.loads(paths[size].read_text())['views']['front']['pixels'])[::10,[17,19,21]]
    assert len(clips[0])==len(clips[1])==len(labels)
    for t in range(0,len(labels),2):
        for j,(x,y) in enumerate(labels[t].round().astype(int)):
            patch=clips[0][t,y-12:y+13,x-12:x+13]
            if patch.shape!=(25,25) or patch.std()<=2: continue
            banks['blue_only'][j].append(patch)
            banks['mixed'][j].append(clips[(i+t//2)%2][t,y-12:y+13,x-12:x+13])
control=here/'front-raise-templates.npz'
joints=('shoulder','elbow','wrist')
with np.load(control) as saved:
    for patches,joint in zip(banks['blue_only'],joints):
        np.testing.assert_array_equal(patches,saved[joint])
weights=here/'mixed-shirt-templates.npz'
np.savez_compressed(weights,**dict(zip(joints,banks['mixed'])))
test=here/'raise-471-green.mp4'
files[test.name]=sha(test)
raw,oblique=observe(test)
images=decode(test,'gray','crop=320:320:0:0',320)
cam={name:{k:v[k] for k in ('projection','world_to_camera','resolution')}
     for name,v in json.loads(paths['seed471'].read_text())['views'].items()}
outputs={'green_oblique_crops':raw}
for name,bank in banks.items():
    _,p=predict(images,oblique,bank,fundamental(cam))
    valid=np.isfinite(p).all(axis=(1,2))
    xyz=np.full((len(p),3,3),np.nan)
    xyz[valid]=reconstruct({'front':p[valid],'oblique':oblique[valid]},cam)
    outputs[name]=xyz
    outputs[name+'_front_px']=p
np.savez_compressed(here/'mixed-shirt-green-predictions.npz',**outputs)
with np.load(paths['seed471'].parents[1]/'motion.npz') as data:
    truth=data['positions_y_up'][::10,[17,19,21]][:,:,[0,2,1]].copy()
truth[:,:,1]*=-1
def height(x):
    return (x[:,2,2]-x[:,0,2])/np.linalg.norm(np.diff(x,axis=1),axis=2).sum(axis=1)
report=dict(frames=len(truth),source_hashes=ids,video_hashes=files,control_sha256=sha(control),
            mixed_sha256=sha(weights),templates_per_joint=list(map(len,banks['mixed'])),
            true_peak=float(height(truth).max()),cases={})
valid=np.isfinite(outputs['blue_only']).all(axis=(1,2))
np.testing.assert_equal(valid,np.isfinite(outputs['mixed']).all(axis=(1,2)))
for name in banks:
    xyz=outputs[name][valid]
    error=100*np.linalg.norm(xyz[:,2]-truth[valid,2],axis=1)
    report['cases'][name]=dict(paired=int(valid.sum()),mean_wrist_cm=float(error.mean()),
        p95_wrist_cm=float(np.percentile(error,95)),estimated_peak=float(height(xyz).max()))
(here/'mixed-shirt-green-results.json').write_text(json.dumps(report,indent=2)+'\n')
