"""Overlay fused world-space estimates and MuJoCo truth on the two current camera frames."""
import json
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from benchmark import folder, root, standing


def project(points,camera):
    blender=points[:,[0,2,1]].copy()
    blender[:,1]*=-1
    clip=np.column_stack([blender,np.ones(len(blender))]) @ (
        np.array(camera['projection']) @ np.array(camera['world_to_camera'])).T
    ndc=clip[:,:2]/clip[:,3:]
    return (ndc*[1,-1]+1)*np.array(camera['resolution'])/2


def main():
    report=json.loads((folder/'expanded-async-fusion-results.json').read_text())
    destination=root/'site/6/camera-session/results'
    with np.load(folder/'expanded-async-fusion-evaluation.npz') as poses:
        for side,idx in [('left',2),('right',3)]:
            skill='raise-'+side
            key=skill+'_front_delayed'
            trial=standing/report['results'][key]['trial']
            cameras=json.loads((trial/'blender-views/calibration-and-joints.json').read_text())['views']
            raw=subprocess.check_output(['ffmpeg','-v','error','-i',str(trial/'paired.mp4'),'-pix_fmt','rgb24','-f','rawvideo','-'])
            frames=np.frombuffer(raw,np.uint8).reshape(-1,320,640,3)
            truth=poses[skill+'_truth_y_up_m'][:,idx]
            estimate=poses[key+'_view_specific_y_up_m'][:,idx]
            projected=[]
            for view in ('front','oblique'):
                target=project(truth,cameras[view])
                np.testing.assert_allclose(target,np.array(cameras[view]['pixels'])[:,18+idx],atol=.002)
                projected.append((target,project(estimate,cameras[view])))
            assert len(frames)==len(truth)
            command=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','640x320',
                     '-r','50','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',
                     str(destination/f'async-{side}.mp4')]
            with subprocess.Popen(command,stdin=subprocess.PIPE) as encoder:
                for n,frame in enumerate(frames):
                    image=Image.fromarray(frame)
                    draw=ImageDraw.Draw(image)
                    for panel,(target,prediction) in enumerate(projected):
                        x,y=target[n]+[320*panel,0]
                        draw.ellipse((x-5,y-5,x+5,y+5),outline='cyan',width=2)
                        if np.isfinite(prediction[n]).all():
                            x,y=prediction[n]+[320*panel,0]
                            draw.line((x-5,y,x+5,y),fill='yellow',width=2)
                            draw.line((x,y-5,x,y+5),fill='yellow',width=2)
                    encoder.stdin.write(image.tobytes())
                encoder.stdin.close()
                if encoder.wait():
                    raise RuntimeError('Video encoding failed')


if __name__=='__main__':
    main()
