"""Compare identical decoded frames with and without magenta marker inpainting."""
from pathlib import Path
import subprocess
import json
import numpy as np
import cv2

import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--left-trial", action="store_true")
parser.add_argument("--both-sides", action="store_true")
args = parser.parse_args()
left = args.left_trial
prefix = "both-" if args.both_sides else ""
root = Path(__file__).resolve().parent
observer = root.parents[1]
source = 'candidates/raise-left-261125461' if left else 'held-out-raises/raise-right'
trial = observer.parents[1]/'motiongpt/standing-set'/source/'standing-controller-50hz-d450-world-arms2x'
side = 0 if left else 1
if left:
    root = root/'left-trial' 
cal = json.loads((trial/'blender-views/calibration-and-joints.json').read_text())
weights = np.load(observer/('azimuth-both-weights.npz' if args.both_sides else 'azimuth-weights.npz'))
sim = np.load(trial/'motion.npz')
truth = sim['positions_y_up'][:,20+side][:,[0,2,1]].copy()
truth[:,1] *= -1
results = {}
for mode in ('original','inpainted'):
    equations = []
    for directory, name in [(root,'front'),(root/'fixed-oblique','oblique')]:
        raw = subprocess.check_output(['ffmpeg','-loglevel','error','-i',str(directory/'raise.mp4'),'-f','rawvideo','-pix_fmt','rgb24','-'])
        frames = np.frombuffer(raw,np.uint8).reshape(-1,320,320,3)
        poses = json.loads((directory/'estimated-poses.json').read_text())
        inputs = []
        for frame in frames:
            if mode == 'inpainted':
                r,g,b = frame.astype(np.int16).transpose(2,0,1)
                mask = ((r-g>35)&(b-g>35)).astype(np.uint8)
                mask = cv2.dilate(mask,np.ones((3,3),np.uint8))
                frame = cv2.inpaint(frame,mask,3,cv2.INPAINT_TELEA)
            inputs.append(frame)
        small = subprocess.check_output(['ffmpeg','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','320x320','-i','-','-vf','scale=40:40:flags=area','-f','rawvideo','-pix_fmt','rgb24','-'], input=np.asarray(inputs).tobytes())
        x = np.frombuffer(small,np.uint8).reshape(len(inputs),-1)/255
        pixels = ((x-weights['mean'])@weights['coef']+weights['intercept']).reshape(-1,4,2)
        matrices = np.array(cal['views'][name]['projection'])@np.linalg.inv([poses[f'frame-{i+1:04d}'] for i in range(len(frames))])
        u,v = (pixels/160-1).transpose(2,0,1)
        equations.extend((u[:,:,None]*matrices[:,None,3]-matrices[:,None,0],-v[:,:,None]*matrices[:,None,3]-matrices[:,None,1]))
    pt = np.linalg.svd(np.stack(equations,axis=2))[2][:,:,-1]
    xyz = pt[:,:,:3]/pt[:,:,3:]
    np.save(root/f'{prefix}{mode}-ablation-world.npy',xyz)
    height = xyz[:,2+side,2]-xyz[:,side,2]
    results[mode] = dict(wrist_error_m=float(np.linalg.norm(xyz[:,2+side]-truth,axis=1).mean()),peak_m=float(height.max()),peak_s=float(sim['time_s'][height.argmax()]))
print(results)
(root/f'{prefix}marker-ablation.json').write_text(json.dumps(results,indent=2)+'\n')
