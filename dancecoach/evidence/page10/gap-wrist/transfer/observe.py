"""Infer without loading pose labels. Keep each view's original 320 px coordinates."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

here=Path(__file__).resolve().parent
page=here.parents[1]
root=page.parents[1]
sys.path[:0]=[str(root/'observer/live-pose'),str(page)]
from serve import MODEL, arm_candidates, mp, vision
from infer_wave_tracker import features,predict

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

protocol=json.loads((here/'protocol.json').read_text())
weights=page/'wave-kernel-with-raise-weights.npz'
spec=vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),num_poses=2)
tracks={}
videos={}
with vision.PoseLandmarker.create_from_options(spec) as estimator, np.load(weights) as kernel:
    for seed in protocol['seeds']:
        video=root/'site/10/wave-420-two-views-50hz.mp4' if seed==420 else page/f'wave-{seed}-50hz.mp4'
        videos[seed]=digest(video)
        raw=subprocess.check_output(['ffmpeg','-v','error','-i',str(video),'-vf','select=not(mod(n\\,10))',
                                    '-fps_mode','passthrough','-f','rawvideo','-pix_fmt','rgb24','-'])
        panels=np.frombuffer(raw,np.uint8).reshape(-1,2,320,320,3)
        predicted=predict(features(video),kernel)
        for i,view in enumerate(protocol['views']):
            key=f'{seed}_{view}'
            tracks[key+'_kernel']=predicted[view][::10]
            for margin,name in [(0,'full'),(32,'crop')]:
                coords=np.full((len(panels),3,2),np.nan)
                for t,panel in enumerate(panels[:,i]):
                    poses=arm_candidates(estimator,panel[margin:320-margin,margin:320-margin],margin,margin,(320,320))
                    if len(poses)==1:
                        for j,part in enumerate(['right_shoulder','right_elbow','right_wrist']):
                            if part in poses[0]:coords[t,j]=np.array(poses[0][part])*320
                tracks[key+'_'+name]=coords
np.savez_compressed(here/'predictions.npz',**tracks)
(here/'run.json').write_text(json.dumps(dict(videos=videos,mediapipe=mp.__version__,weights=digest(weights),
    pose_model=digest(MODEL),protocol=digest(here/'protocol.json'),predictions=digest(here/'predictions.npz')),indent=2)+'\n')
