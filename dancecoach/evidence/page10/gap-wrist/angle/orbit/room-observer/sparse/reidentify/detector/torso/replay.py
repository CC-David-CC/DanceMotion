"""Overlay the frozen arm association on both original wave views after scoring."""
from pathlib import Path
import json,subprocess
import cv2
import numpy as np

here=Path(__file__).resolve().parent
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--vitpose',choices=['blue','green'])
appearance=parser.parse_args().vitpose
take='open713large' if appearance else 'wave914small'
results=here/'box/vitpose' if appearance else here
inputs=here/'inputs'/take/appearance if appearance else here.parents[3]/take/'room'
rig=json.loads((here.parents[4]/take/'cameras.json').read_text())
coach=here.parents[9]
joints=np.load(coach/rig['trial']/'motion.npz')['positions_y_up'][:,21][:,[0,2,1]]*[1,-1,1]
rows={r['tick']:r for r in json.loads((results/'frozen.json').read_text()) if
      (r['take'],r['appearance'],r['method'])==(take,appearance or 'room','arm_torso')}
loss=[] if appearance else json.loads((here.parents[1]/'cotracker-scores.json').read_text())[take]['interruptions']
name=f'vitpose-open-{appearance}.mp4' if appearance else 'wave-torso-recovery.mp4'
dst=coach/'site/10/wrist-track'/name
with subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pixel_format','bgr24','-video_size','640x360',
                       '-framerate','5','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(dst)],stdin=subprocess.PIPE) as enc:
    for tick in range(0,len(joints),10):
        point=rows.get(tick,{}).get('world_m')
        images=[]
        for view in ('front','oblique'):
            img=cv2.imread(str(inputs/view/f'frame-{tick+1:04d}.jpg'))
            cam=rig['views'][view]
            ext=np.array(cam['world_to_camera'])
            m=np.array(cam['projection'])@(ext if ext.ndim==2 else ext[tick])
            def px(pos):
                h=m@np.r_[pos,1]
                return tuple(np.rint((h[:2]/h[3]+[1,-1])*[160,-160]).astype(int))
            cv2.circle(img,px(joints[tick]),5,(255,255,0),1,cv2.LINE_AA)
            if point is not None:cv2.drawMarker(img,px(point),(0,255,255),cv2.MARKER_CROSS,11,1,cv2.LINE_AA)
            images.append(img)
        frame=cv2.copyMakeBorder(np.hstack(images),0,40,0,0,cv2.BORDER_CONSTANT)
        status='Initial reference' if tick==0 else 'No stereo estimate' if point is None else f'Error {100*np.linalg.norm(joints[tick]-point):.1f} cm'
        cv2.putText(frame,f'{tick/50:.2f} s   {status}'+('   Flow interruption' if tick in loss else ''),(12,345),
                    cv2.FONT_HERSHEY_SIMPLEX,.6,(240,240,240),1,cv2.LINE_AA)
        enc.stdin.write(frame.tobytes())
    enc.stdin.close()
    assert enc.wait()==0
