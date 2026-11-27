"""Carry a missing per-view joint by verified optical flow up to 20 frames from detection."""
import argparse
import os
from pathlib import Path
import json
import cv2
import numpy as np
from count_observed_waves import here, intersect, count

cv2.setNumThreads(1)
cams = json.loads((here/'composed-half-speed/camera-matrices.json').read_text())
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--scene', choices=('mesh-black','mesh-gray','bank714-gray','bank714-scaled','bank714-detector','bank714-padded','held-thighs','held-torso','bank914-thighs','bank914-torso'))
parser.add_argument('--repeat-frame-50', type=int, choices=(6,18), help='Repeat source tick 50 to create a timing control on the scaled bank clip.')
args = parser.parse_args()
scene_name = args.scene
if args.repeat_frame_50 and scene_name!='bank714-scaled':
    parser.error('Timing controls use the bank714-scaled scene.')
root = Path(os.environ.get('WAVE_CAPTURE_ROOT', here/'arm-heatmap-transfer'))
results = {}
for scene in ([scene_name] if scene_name else ('mesh-black','mesh-gray')):
    directory = root/scene
    zoom_path = directory/'zoom.json'
    zoom = json.loads(zoom_path.read_text()) if zoom_path.exists() else {}
    frames = directory.with_name('bank714-gray') if scene in ('bank714-scaled','bank714-detector','bank714-padded') else directory
    output_dir = directory/'background-weights'
    if args.repeat_frame_50:
        output_dir = directory/f'hold-{args.repeat_frame_50}'
        output_dir.mkdir(exist_ok=True)
    for pair in ('original','varied'):
        coords, ages, matrices = [], [], []
        for view,cam in cams.items():
            m = np.asarray(cam['projection']) @ np.asarray(cam['world_to_camera'])
            matrices.append(np.stack([(m[0]+m[3])*160,(m[3]-m[1])*160,m[3]]))
            with np.load(directory/'background-weights'/f'pred-wave-{view}.npz') as data:
                a,b = [data[key][:,[0,1,3,5]] for key in (pair,pair+'_mirror')]
            frame_ids = np.arange(len(a))
            if args.repeat_frame_50:
                frame_ids = np.insert(frame_ids,51,[50]*args.repeat_frame_50)
                a,b = a[frame_ids],b[frame_ids]
            if zoom:
                center = zoom[view]['center_px']
                scale = zoom[view]['scale']
                a = center+(a-center)/scale
                b = center+(b-center)/scale
            direct = np.linalg.norm(a-b,axis=2)<=4
            if zoom:
                direct[:zoom[view].get('acquired_tick',0)] = False
            uv = (a+b)/2
            uv[~direct] = np.nan
            age = np.where(direct,0,-1)
            previous = None
            for t in range(len(uv)):
                current = cv2.imread(str(frames/view/f'frame-{frame_ids[t]+1:04}.png'),cv2.IMREAD_GRAYSCALE)
                assert current is not None
                if previous is not None:
                    ids = np.flatnonzero(~direct[t] & (age[t-1]>=0) & (age[t-1]<20))
                    if len(ids):
                        old = uv[t-1,ids].astype(np.float32).reshape(-1,1,2)
                        options = dict(winSize=(21,21),maxLevel=3)
                        pred,ok,_ = cv2.calcOpticalFlowPyrLK(previous,current,old,None,**options)
                        back,ok2,_ = cv2.calcOpticalFlowPyrLK(current,previous,pred,None,**options)
                        valid = (ok[:,0]>0)&(ok2[:,0]>0)&(np.linalg.norm(back-old,axis=2)[:,0]<=2)
                        valid &= ((pred[:,0]>=0)&(pred[:,0]<320)).all(axis=1)
                        kept = ids[valid]
                        uv[t,kept] = pred[valid,0]
                        age[t,kept] = age[t-1,kept]+1
                previous = current
            coords.append(uv)
            ages.append(age)
        valid = np.all(np.array(ages)>=0,axis=0)
        xyz = np.full((*valid.shape,3),np.nan)
        for t,j in zip(*np.nonzero(valid)):
            point = intersect(matrices,[p[t,j] for p in coords])
            if point is not None:
                xyz[t,j] = point
        output = output_dir/f'{pair}-arm-flow.npz'
        np.savez_compressed(output,xyz=xyz,view_age_frames=ages,view_pixels=coords)
        results[f'{scene}-{pair}'] = count(xyz)
destination = root
if scene_name:
    destination = destination/scene_name
if args.repeat_frame_50:
    destination = output_dir
    np.save(destination/'source-ticks.npy',frame_ids)
(destination/'flow-wave-counts.json').write_text(json.dumps(results,indent=2)+'\n')
