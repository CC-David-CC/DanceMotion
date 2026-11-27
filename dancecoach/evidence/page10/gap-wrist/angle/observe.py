"""Freeze calibrated-rig and new-rig predictions before reading evaluation labels."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import numpy as np
here=Path(__file__).resolve().parent
page=here.parents[1]
root=page.parents[1]
sys.path[:0]=[str(page),str(root/'observer/live-pose')]
from infer_wave_tracker import predict
from serve import MODEL,arm_candidates,mp,vision

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

protocol=json.loads((here/'protocol.json').read_text())
weights=page/'wave-kernel-with-raise-weights.npz'
options=vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),num_poses=2)
tracks={};videos={}
with np.load(weights) as model, vision.PoseLandmarker.create_from_options(options) as estimator:
    for seed in protocol['seeds']:
        old=root/'site/10/wave-420-two-views-50hz.mp4' if seed==420 else page/f'wave-{seed}-50hz.mp4'
        for rig,video in [('old',old),('new',here/str(seed)/'capture.mp4')]:
            key=f'{seed}_{rig}'
            videos[key]=digest(video)
            def frames(filters,fmt,shape):
                raw=subprocess.check_output(['ffmpeg','-v','error','-i',str(video),'-vf','select=not(mod(n\\,10))'+filters,
                        '-fps_mode','passthrough','-pix_fmt',fmt,'-f','rawvideo','-'])
                return np.frombuffer(raw,np.uint8).reshape(shape)
            rgb=frames('','rgb24',(-1,2,320,320,3))
            for flip in (False,True):
                filters=(',hflip' if flip else '')+',scale=64:128:flags=area'
                x=frames(filters,'gray',(-1,2,4096)).astype(np.float32)/255
                for view,points in predict(x,model).items():
                    if flip:points[:,:,0]=319-points[:,:,0]
                    tracks[f'{key}_{view}_'+('flipped' if flip else 'kernel')]=points
            for i,view in enumerate(('front','oblique')):
                points=np.full((len(rgb),3,2),np.nan)
                for t,im in enumerate(rgb[:,i]):
                    poses=arm_candidates(estimator,im)
                    if len(poses)==1:
                        for j,part in enumerate(('right_shoulder','right_elbow','right_wrist')):
                            if part in poses[0]:points[t,j]=np.array(poses[0][part])*320
                tracks[f'{key}_{view}_lite']=points
np.savez_compressed(here/'predictions.npz',**tracks)
(here/'run.json').write_text(json.dumps(dict(videos=videos,protocol=digest(here/'protocol.json'),weights=digest(weights),
    pose_model=digest(MODEL),mediapipe=mp.__version__,predictions=digest(here/'predictions.npz')),indent=2)+'\n')
