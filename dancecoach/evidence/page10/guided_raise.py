"""Test epipolar-guided front RGB template matching on a separate generated raise."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import warnings

import cv2
import numpy as np

here = Path(__file__).resolve().parent
root = here.parents[1]
sys.path.insert(0,str(root/'observer/single_view'))
from guided_front import predict
from benchmark import source_id
from refine_arm_reach import fundamental
from triangulate import reconstruct

cv2.setNumThreads(2)
configs=json.loads((here/'raise-crop-results.json').read_text())['trials']
videos={'0.9':root/'site/10/raise-right-two-views.mp4','1.1':here/'raise-right-larger-two-views.mp4',
        'seed471':here/'raise-right-471-two-views.mp4'}
paths={k:root/v['calibration'] for k,v in configs.items()}
source={k:source_id(path.parents[2]) for k,path in paths.items()}
assert source['seed471'] not in {source['0.9'],source['1.1']}
radius=12


def frames(name):
    assert hashlib.sha256(videos[name].read_bytes()).hexdigest()==configs[name]['video_sha256']
    data=subprocess.check_output(['ffmpeg','-v','error','-i',str(videos[name]),'-vf','crop=320:320:0:0',
                                  '-f','rawvideo','-pix_fmt','gray','-'])
    return np.frombuffer(data,np.uint8).reshape(-1,320,320)


bank=[[],[],[]]
for name in ('0.9','1.1'):
    pixels=np.asarray(json.loads(paths[name].read_text())['views']['front']['pixels'])[::10,[17,19,21]]
    for image,labels in zip(frames(name)[::2],pixels[::2],strict=True):
        for templates,(x,y) in zip(bank,labels.round().astype(int)):
            patch=image[y-radius:y+radius+1,x-radius:x+radius+1]
            if patch.shape==(2*radius+1,)*2 and patch.std()>2:
                templates.append(patch.copy())
weights=here/'front-raise-templates.npz'
np.savez_compressed(weights,**{k:np.asarray(v) for k,v in zip(('shoulder','elbow','wrist'),bank)})
test='seed471'
# Prediction uses only the test RGB frames, the oblique detector and the camera matrices.
views={k:{f:v[f] for f in ('resolution','projection','world_to_camera')}
       for k,v in json.loads(paths[test].read_text())['views'].items()}
matrix=fundamental(views)
with np.load(here/'raise-crop-landmarks.npz') as stored:
    oblique=np.stack([stored[f'{test}_oblique_margin_{n}'] for n in (0,16,32)])
with warnings.catch_warnings():
    warnings.simplefilter('ignore',RuntimeWarning)
    observed=np.nanmedian(oblique,axis=0)
unguided,guided=predict(frames(test),observed,bank,matrix)

output=here/'guided-raise-predictions.npz'
np.savez_compressed(output,oblique=observed,front_guided=guided,front_unguided=unguided)
with np.load(output) as frozen:
    assert np.array_equal(frozen['front_guided'],guided,equal_nan=True)
front_truth=np.asarray(json.loads(paths[test].read_text())['views']['front']['pixels'])[::10,[17,19,21]]
with np.load(paths[test].parents[1]/'motion.npz') as motion:
    world=motion['positions_y_up'][::10,[17,19,21]][:,:,[0,2,1]].copy()
world[:,:,1]*=-1
def rise(x):
    return (x[:,2,2]-x[:,0,2])/np.linalg.norm(np.diff(x,axis=1),axis=2).sum(axis=1)
peak=int(rise(world).argmax())
report=dict(source_hashes=source,observer_sha256=json.loads((here/'raise-crop-results.json').read_text())['model_sha256'],
            weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),predictions_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
            comparison='Same frames for both methods; synchronized calibrated views, eight-pixel epipolar band, fixed mesh and background.',
            truth_peak_frame_5hz=peak,truth_peak_arm_lengths=float(rise(world).max()),frames=len(world))
wrist_ok=np.isfinite(guided[:,2]).all(axis=1)
paired=np.isfinite(guided).all(axis=(1,2))
for key,p in [('unguided',unguided),('guided',guided)]:
    wrist=np.linalg.norm(p[wrist_ok,2]-front_truth[wrist_ok,2],axis=1)
    xyz=reconstruct({'front':p[paired],'oblique':observed[paired]},views)
    error=100*np.linalg.norm(xyz[:,2]-world[paired,2],axis=1)
    report[key]=dict(wrist_frames=int(wrist_ok.sum()),mean_pixel_error=float(wrist.mean()),
        peak_frame_pixel_error=float(np.linalg.norm(p[peak,2]-front_truth[peak,2])) if wrist_ok[peak] else None,
        complete_arm_frames=int(paired.sum()),mean_wrist_3d_error_cm=float(error.mean()),
        p95_wrist_3d_error_cm=float(np.percentile(error,95)),estimated_peak_arm_lengths=float(rise(xyz).max()),
        estimated_peak_frame_5hz=int(np.where(paired)[0][rise(xyz).argmax()]))
(here/'guided-raise-results.json').write_text(json.dumps(report,indent=2)+'\n')
