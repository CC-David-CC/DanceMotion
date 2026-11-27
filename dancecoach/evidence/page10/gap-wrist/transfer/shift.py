"""Same decoded panels and arm geometry, with horizontal framing changed by 10%."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

here=Path(__file__).resolve().parent
page=here.parents[1]
root=page.parents[1]
sys.path.insert(0,str(page))
from infer_wave_tracker import predict

# 32 native pixels equals six and two fifths of the 64 feature pixels. Apply
# the translation before area resampling. Black padding introduces a visible border on the gray stage.
shifts=[0,-32,32]
protocol=json.loads((here/'protocol.json').read_text())
tracks={}
with np.load(page/'wave-kernel-with-raise-weights.npz') as model:
    for seed in protocol['seeds']:
        clip=root/'site/10/wave-420-two-views-50hz.mp4' if seed==420 else page/f'wave-{seed}-50hz.mp4'
        for shift in shifts:
            filters=['select=not(mod(n\\,10))']
            if shift:
                # Shift the original full panel, then crop back to sensor extent.
                filters+= [f'pad=352:640:{max(0,shift)}:0:black',f'crop=320:640:{max(0,-shift)}:0']
            filters+=['scale=64:128:flags=area']
            raw=subprocess.check_output(['ffmpeg','-v','error','-i',str(clip),'-vf',','.join(filters),
                '-fps_mode','passthrough','-pix_fmt','gray','-f','rawvideo','-'])
            features=np.frombuffer(raw,np.uint8).reshape(-1,2,4096).astype(np.float32)/255
            for view,points in predict(features,model).items():
                tracks[f'{seed}_{view}_{shift}']=points
np.savez_compressed(here/'shift-predictions.npz',**tracks)
# Evaluate only after writing predictions for every condition.
base=json.loads((here/'results.json').read_text())
summary={}
with np.load(here/'shift-predictions.npz') as predictions:
    for key,r in base['results'].items():
        seed,view=key.split('_')
        cam=root/f'motiongpt/standing-set/candidates/right-wave-261125{seed}/standing-controller-50hz-d450/blender-views/calibration-and-joints.json'
        joints=np.asarray(json.loads(cam.read_text())['views'][view]['pixels'])[::10,[17,19,21]]
        truth=np.array(r['truth'])
        for shift in shifts:
            assert np.all((joints[:,:,0]+shift>=0)&(joints[:,:,0]+shift<320))
            p=predictions[f'{key}_{shift}']
            lengths=np.linalg.norm(np.diff(p,axis=1),axis=2)
            valid=np.isfinite(p).all(axis=(1,2)) & (lengths.min(axis=1)>=2) & ((p>=0)&(p<=320)).all(axis=(1,2))
            decisions=np.where(valid,np.sign(p[:,0,1]-p[:,2,1]),0).astype(int)
            if shift==0: assert decisions.tolist()==r['methods']['kernel']['calls']
            summary[f'{key}_{shift}']=dict(frames=len(truth),reported=int(valid.sum()),correct=int((decisions==truth).sum()),
                actually_above=int((truth>0).sum()),called_above=int((decisions>0).sum()),correct_above=int(((decisions>0)&(truth>0)).sum()))
(here/'shift-results.json').write_text(json.dumps(dict(translation_px=shifts,predictions_sha256=hashlib.sha256((here/'shift-predictions.npz').read_bytes()).hexdigest(),results=summary),indent=2)+'\n')
for shift in shifts:
    rows=[v for k,v in summary.items() if k.endswith('_'+str(shift))]
    print(shift,{k:sum(row[k] for row in rows) for k in rows[0]})
