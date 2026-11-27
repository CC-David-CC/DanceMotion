"""Freeze phone-sized RGB observations, then score the right arm against the projected bank."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here.parent/'evidence/page10'), str(here.parent/'observer/single_view')]
from replay_pose_service import infer
from triangulate import reconstruct

folder = here/'raise-471-projections'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--appearance', choices=['rgb','skin','rgb-wide','skin-wide'],default='rgb')
appearance=parser.parse_args().appearance
capture_dir = folder/(appearance+'-samples')
names = ('cam-0488','cam-0662')
arm = ('right_shoulder','right_elbow','right_wrist')
inputs = []
calibration = {}
for name in names:
    capture = json.loads((capture_dir/name/'capture.json').read_text())
    assert capture['design']['path']=='stationary'
    if appearance!='rgb':
        baseline=json.loads((folder/'rgb-samples'/name/'capture.json').read_text())
        if appearance.endswith('-wide'):
            assert np.isclose(baseline['design']['focal_length_mm'],2.5*capture['design']['focal_length_mm'])
        else:
            assert baseline['design']==capture['design'] and baseline['projection']==capture['projection']
        keys=('frame','video_s','world_to_camera')
        assert [[s[k] for k in keys] for s in baseline['samples']]==[[s[k] for k in keys] for s in capture['samples']]
    size = capture['design']['resolution_px']
    calibration[name] = dict(resolution=size, projection=capture['projection'],
                             world_to_camera=capture['samples'][0]['world_to_camera'])
    for sample in capture['samples']:
        png = capture_dir/name/sample['filename']
        assert hashlib.sha256(png.read_bytes()).hexdigest()==sample['sha256']
        with Image.open(png) as im:
            im = im.convert('RGB')
            im.thumbnail((480,480),Image.Resampling.LANCZOS)
            output = BytesIO()
            im.save(output,format='JPEG',quality=75)
        jpeg = png.with_suffix('.jpg')
        jpeg.write_bytes(output.getvalue())
        inputs.append(dict(camera=name,frame=sample['frame']-1,jpeg=str(jpeg.relative_to(folder)),
                           sha256=hashlib.sha256(output.getvalue()).hexdigest()))
predictions = infer([(folder/row['jpeg']).read_bytes() for row in inputs])
assert len(inputs)==len(predictions)
for row, prediction in zip(inputs,predictions):
    row['observation']=prediction
frozen=folder/(appearance+'-observations.json')
frozen.write_text(json.dumps(inputs,indent=2)+'\n')

with np.load(folder/'arm-projections.npz') as source:
    truth = source['world_arm_xyz_m']
    pixels = {name:source['pixels'][list(source['camera_ids']).index(name)] for name in names}
estimates={}
views={}
for name in names:
    rows=[r for r in inputs if r['camera']==name]
    joints=np.full((len(rows),3,2),np.nan)
    indices=np.array([r['frame'] for r in rows])
    for i,row in enumerate(rows):
        found=row['observation']
        if found['detected_up_to_two']==1:
            for j,key in enumerate(arm):
                if key in found['points']:
                    joints[i,j]=np.array(found['points'][key])*calibration[name]['resolution']
    if appearance.endswith('-wide'):
        native=calibration[name]
        transform=np.array(native['projection']) @ np.array(native['world_to_camera'])
        clip=truth @ transform[:,:3].T+transform[:,3]
        pixels[name]=(1+clip[:,:,:2]/clip[:,:,3:4]*[1,-1])*np.array(native['resolution'])/2
    estimates[name]=joints
    wrist=np.isfinite(joints[:,2,0])
    errors=np.linalg.norm((joints[:,2]-pixels[name][indices,2])/calibration[name]['resolution'][0]*480,axis=1)
    views[name]=dict(frames=len(rows),single_pose=sum(r['observation']['detected_up_to_two']==1 for r in rows),
                     wrist=int(wrist.sum()),complete_arm=int(np.isfinite(joints).all(axis=(1,2)).sum()),
                     median_wrist_error_in_sender_pixels=float(np.median(errors[wrist])) if wrist.any() else None)
assert [r['frame'] for r in inputs if r['camera']==names[0]]==indices.tolist()
paired=np.isfinite(estimates[names[0]]).all(axis=2)&np.isfinite(estimates[names[1]]).all(axis=2)
errors=[]
for i in np.flatnonzero(paired[:,2]):
    xyz=reconstruct({v:estimates[n][i,2] for v,n in zip(('front','oblique'),names)},
                    {v:calibration[n] for v,n in zip(('front','oblique'),names)})
    errors.append(dict(frame=int(indices[i]),xyz_m=xyz.tolist(),wrist_error_cm=float(100*np.linalg.norm(xyz-truth[indices[i],2]))))
report=dict(frozen_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest(),views=views,paired_wrist=len(errors),
            paired_arm=int(paired.all(axis=1).sum()),paired_wrist_results=errors,
            world_peak_frame=145,peak_wrist_paired=any(r['frame']==145 for r in errors))
(folder/(appearance+'-stereo.json')).write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k!='paired_wrist_results'}))
