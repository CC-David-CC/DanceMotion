"""Build the paired 50 Hz videos and synchronized first-camera-space observations."""
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

here = Path(__file__).resolve().parent
out = here.parents[1]/'site/8'
room = here.parents[1]/'observer/single_view/moving-sweep/marked-room'


def center(cam):
    return -cv2.Rodrigues(cam[:3])[0].T @ cam[3:]


for name, path in [('right', room), ('left', room/'left-trial')]:
    subprocess.run(['ffmpeg','-loglevel','error','-y','-i',str(path/'raise.mp4'),'-i',str(path/'fixed-oblique/raise.mp4'),
                    '-filter_complex','hstack', '-an','-c:v','libx264','-crf','16','-pix_fmt','yuv420p',
                    '-movflags','+faststart',str(out/f'{name}.mp4')],check=True)
    with np.load(here/f'{name}-room.npz') as scene, np.load(here/f'{name}-session.npz') as obs:
        frames = obs['frame']
        np.testing.assert_array_equal(frames, scene['frame'])
        np.testing.assert_array_equal(frames, np.arange(1,len(frames)+1))
        np.testing.assert_allclose(obs['time_s'], frames/50)
        data = dict(markers=scene['points_first_camera_m'], fixed=center(obs['fixed_camera']),
                    moving=np.array([center(c) for c in scene['world_to_camera_rotvec_translation']]),
                    joints=obs['points_first_camera_m'], times=obs['time_s'])
        overlay=[]
        for pose,joints in zip(scene['world_to_camera_rotvec_translation'],data['joints'],strict=True):
            points=np.vstack([data['markers'],joints])
            projected,_=cv2.projectPoints(points,pose[:3],pose[3:],scene['intrinsics'],None)
            overlay.append(projected.reshape(-1,2))
        data['moving_overlay_px']=np.round(overlay,2)
        (out/f'{name}.json').write_text(json.dumps({k:v.round(5).tolist() for k,v in data.items()},separators=(',',':')))
