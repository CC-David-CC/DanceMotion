"""RGB decoding and oblique pose inference for shirt appearance experiments."""
import hashlib
import subprocess
import warnings

import numpy as np
from serve import MODEL, arm_candidates, mp, vision

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def decode(path,pixels,filter_name,width):
    data=subprocess.check_output(['ffmpeg','-v','error','-i',str(path),'-vf',filter_name,
                                  '-f','rawvideo','-pix_fmt',pixels,'-'])
    shape=(-1,320,width) if pixels=='gray' else (-1,320,width,3)
    return np.frombuffer(data,np.uint8).reshape(shape)

def observe(video,stride=1):
    opts=vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),num_poses=2)
    oblique=decode(video,'rgb24','crop=320:320:0:320',320)[::stride]
    raw=np.full((3,len(oblique),3,2),np.nan)
    with vision.PoseLandmarker.create_from_options(opts) as estimator:
        for i,m in enumerate((0,16,32)):
            for t,im in enumerate(oblique):
                poses=arm_candidates(estimator,im[m:320-m,m:320-m],m,m,(320,320))
                if len(poses)==1:
                    for j,joint in enumerate(('right_shoulder','right_elbow','right_wrist')):
                        if joint in poses[0]:
                            raw[i,t,j]=np.array(poses[0][joint])*320
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        return raw,np.nanmedian(raw,axis=0)
