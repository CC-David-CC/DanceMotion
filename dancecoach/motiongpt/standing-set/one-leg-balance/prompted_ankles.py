"""Evaluate frozen bilateral ankle tracking on independent MotionGPT balance attempts."""
import json
import subprocess
import sys

import cv2
import mujoco
import numpy as np

from score import here, digest, rig
from stereo_ankles import triangulate

constrained='--constrained' in sys.argv
suite='constrained' if constrained else 'prompted'
out=here/f'ankle-{suite}'
out.mkdir(exist_ok=True)
calpath=here/'balance-left-1-views/blender-views/calibration-and-joints.json'
views=('front','oblique')
cameras=json.loads(calpath.read_text())['views']
matrices=[np.array(cameras[v]['projection'])@cameras[v]['world_to_camera'] for v in views]
trials={}
for case in json.loads((here/'protocol.json').read_text())['cases']:
    side=case['stance']
    trial=here/f"balance-{side}-{case['seed']}"/'standing-controller-50hz-d450-arm-gravity-weight-shift'
    assert json.loads((trial.parent/'generation.json').read_text())['prompt']==case['prompt']
    if constrained:
        folder=here/'prompted-transfer-control'/f'{side}-constrained'
        trial,=folder.glob('standing-*-flat-roll-ankles')
    trials[side]=trial
    dest=out/side
    dest.mkdir(exist_ok=True)
    subprocess.run([sys.executable,str(here.parents[1]/'render_bend_skin.py'),'--trial',str(trial),
                    '--calibration',str(calpath),'--plain','--black-background','--frames-dir',str(dest),
                    '--output',str(dest/'paired.mp4')],check=True)

for mode in ('trained','tracked'):
    subprocess.run(['bash',str(here/'observe_recovery.sh'),'--'+mode,suite],check=True)

summary=[]
for side,streams in [('left','AB'),('right','CD')]:
    trial=trials[side]
    report=json.loads((trial/'report.json').read_text())
    trial_rig=trial/'actuated_model.xml' if constrained else rig
    assert digest(trial_rig)==report['rig_sha256']
    model=mujoco.MjModel.from_xml_path(str(trial_rig))
    data=mujoco.MjData(model)
    pelvis=model.body('body_pelvis').id
    floor=model.geom('floor').id
    soles=[[g for g in range(model.ngeom) if model.geom(g).name.startswith('sole_'+foot+'_')] for foot in ('left','right')]
    with np.load(trial/'motion.npz') as motion:
        positions=motion['positions_y_up']
        times=motion['time_s']
        qpos=motion['realized_qpos']
        loads=motion['ground_normal_N_left_right_other']
    first_body_contact=np.flatnonzero(loads[:,2]>0)
    first_contact=int(first_body_contact[0]) if len(first_body_contact) else len(times)
    for mode in ('trained','tracked'):
        pred_path=out/f'{mode}-recovery-ankle-predictions.json'
        points={(r['stream'],r['frame']):r['ankles'] for r in json.loads(pred_path.read_text())['records']}
        records=[]
        video=here.parents[2]/'site/6'/f'{suite}-ankles-{side}.mp4'
        if mode=='tracked':
            encoder=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s','640x384',
                '-r','5','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(video)],stdin=subprocess.PIPE)
        for i in range(0,len(times),10):
            truth=positions[i,8,1]-positions[i,7,1]
            free=int(truth>0)
            data.qpos[:]=qpos[i]
            mujoco.mj_fwdPosition(model,data)
            clearance=min(mujoco.mj_geomDistance(model,data,floor,g,2,None) for g in soles[free])
            supported=bool(i<first_contact and loads[i,1-free]>0 and loads[i,free]==0 and abs(truth)>.03 and clearance>=.03)
            upright=bool(data.xmat[pelvis,8]>=np.cos(np.deg2rad(15)))
            ankles=[triangulate([points[s,i+1][j] for s in streams],matrices) for j in (0,1)]
            dz=float(ankles[1][2]-ankles[0][2]) if all(a is not None for a in ankles) else None
            correct=dz is not None and np.sign(truth)*dz>.03
            records.append(dict(frame=i+1,time_s=float(times[i]),reference_m=float(truth),estimate_m=dz,
                                supported=supported,upright=upright,correct_side=bool(correct)))
            if mode=='tracked':
                panels=[]
                for v,s,m in zip(views,streams,matrices):
                    image=cv2.imread(str(out/side/v/f'frame-{i+1:04d}.png'))
                    for j,p in enumerate(points[s,i+1]):
                        x,y,z=positions[i,7+j]
                        clip=m@np.array([x,-z,y,1])
                        xy=np.rint(160*(1+clip[:2]/clip[3]*[1,-1])).astype(int)
                        cv2.circle(image,tuple(xy),4,(255,240,80),1)
                        if p is not None:
                            cv2.drawMarker(image,tuple(p),(40,220,255),cv2.MARKER_CROSS,9,1)
                    panels.append(image)
                frame=np.vstack((np.hstack(panels),np.zeros((64,640,3),np.uint8)))
                state='non-foot floor contact occurred' if i>=first_contact else 'supported lift' if supported else 'outside lift gate'
                measured='unavailable' if dz is None else f'{dz*100:+.1f} cm'
                for y,line in [(342,f'{times[i]:.2f} s   {state}   |   yellow: RGB    cyan: MuJoCo'),
                               (367,f'Right minus left ankle height:  RGB {measured}    reference {truth*100:+.1f} cm')]:
                    cv2.putText(frame,line,(8,y),cv2.FONT_HERSHEY_SIMPLEX,.48,(220,235,235),1,cv2.LINE_AA)
                encoder.stdin.write(frame.tobytes())
        if mode=='tracked':
            encoder.stdin.close()
            if encoder.wait(): raise RuntimeError('Replay encoding failed')
        gate=[r for r in records if r['supported']]
        summary.append(dict(prompted_stance=side,observer=mode,target_sha256=digest(trial.parent/'motion.npz'),
                            realized_sha256=digest(trial/'motion.npz'),predictions_sha256=digest(pred_path),
                            first_nonfoot_contact_s=float(times[first_contact]) if first_contact<len(times) else None,
                            samples=len(records),supported_samples=len(gate),supported_correct=sum(r['correct_side'] for r in gate),
                            upright_supported=sum(r['upright'] for r in gate),records=records))
(out/'scores.json').write_text(json.dumps(summary,indent=2)+'\n')
