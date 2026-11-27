"""Score the free-root trials and render the stance-drive result against its target."""
import hashlib
import json
from pathlib import Path
import subprocess

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

here=Path(__file__).resolve().parent
site=here.parents[2]/'site/6/walk-turn'
rig=here.parents[3]/'data/mujoco_step66/actuated_model.xml'
with np.load(here/'motion.npz') as a:
    source=a['posed_joints']
target=source[-1,0]-source[0,0]
# Source +Z is forward and -X is dancer-right; rig +Y is forward and +X right.
goal=np.array([target[2],-target[0]])
rows={}
for path in sorted(here.glob('actuated-*/report.json')):
    report=json.loads(path.read_text())
    assert report['target_sha256']==hashlib.sha256((here/'motion.npz').read_bytes()).hexdigest()
    assert report['rig_sha256']==hashlib.sha256(rig.read_bytes()).hexdigest()
    with np.load(path.parent/'motion.npz') as data:
        times=data['time_s']
        load=data['ground_normal_N_left_right_other']
        assert np.allclose(np.diff(times),.02) and times[-1]<=len(source)/30
        model=mj.MjModel.from_xml_path(str(rig))
        result=data['realized_qpos'][-1,[1,0]]-model.qpos0[[1,0]]
        impacts=np.flatnonzero(load[:,2]>1)
        passed=bool(not impacts.size and np.max(np.abs(result-goal))<=.5)
    surfaces=json.loads((path.parent/'surface-loads.json').read_text())
    name='moving_reference' if 'moving-reference' in path.parent.name else 'stance_drive' if '-drive-' in path.parent.name else 'baseline'
    rows[name]=dict(trial=path.parent.name,passed=passed,samples=len(times),sole_loaded_samples=int((load[:,:2].sum(1)>1).sum()),
        sole_only_samples=int(((load[:,:2].sum(1)>1)&(load[:,2]<=1)).sum()),target_forward_right_m=goal.tolist(),
        realized_forward_right_m=result.tolist(),first_nonsole_s=float(times[impacts[0]]) if impacts.size else None,
        first_nonsole_surfaces_N={k:v for k,v in surfaces[impacts[0]].items() if not k.startswith('sole_')} if impacts.size else {})
    with np.load(path.parent/'motion.npz') as run:
        frame=int(np.argmin(np.abs(times-.2)))
        pose=run['positions_y_up'][frame]
        rows[name]['right_ankle_forward_of_pelvis_at_0_2_s_m']=dict(
            reference=float(source[6,28,2]-source[6,0,2]),realized=float(pose[0,2]-pose[8,2]))
assert set(rows)=={'baseline','stance_drive','moving_reference'}
(here/'actuated-results.json').write_text(json.dumps(rows,indent=2)+'\n')

trial=here/rows['stance_drive']['trial']
reference=here/'scenes/walk_turn_n01/mujoco'
target_model=mj.MjModel.from_xml_path(str(reference/'model.xml'))
target_data=mj.MjData(target_model)
actual=mj.MjData(model)
font=ImageFont.truetype('DejaVuSans.ttf',17)
def camera(azimuth):
    cam=mj.MjvCamera()
    cam.azimuth=azimuth
    cam.elevation=-12
    cam.distance=3.4
    return cam
ref_cam,act_cam=camera(70),camera(160)
with np.load(reference/'reference.npz') as ref,np.load(trial/'motion.npz') as run, \
        mj.Renderer(target_model,240,320) as left,mj.Renderer(model,240,320) as right, \
        subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','640x310','-r','50','-i','-',
                          '-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(site/'actuated.mp4')],stdin=subprocess.PIPE) as proc:
    qref=ref['qpos']
    states,times,loads=(run[k] for k in ('realized_qpos','time_s','ground_normal_N_left_right_other'))
    for pose,t,load in zip(states,times,loads):
        # Integrate on the rotation manifold between source samples for the display.
        index=min(int(t*30),len(qref)-1)
        target_data.qpos[:]=qref[index]
        if index+1<len(qref):
            velocity=np.empty(target_model.nv)
            mj.mj_differentiatePos(target_model,velocity,1/30,qref[index],qref[index+1])
            mj.mj_integratePos(target_model,target_data.qpos,velocity,t-index/30)
        actual.qpos[:]=pose
        mj.mj_forward(model,actual);mj.mj_forward(target_model,target_data)
        ref_cam.lookat[:]=[*target_data.qpos[:2],.85];act_cam.lookat[:]=[*pose[:2],.85]
        left.update_scene(target_data,camera=ref_cam);right.update_scene(actual,camera=act_cam)
        frame=Image.new('RGB',(640,310),'#16232b')
        frame.paste(Image.fromarray(left.render()),(0,32));frame.paste(Image.fromarray(right.render()),(320,32))
        draw=ImageDraw.Draw(frame)
        draw.text((8,4),'Kimodo reference',font=font);draw.text((328,4),'Actuated rig · stance drive',font=font)
        draw.text((8,278),f'{t:.2f} s    Floor load    Left sole {load[0]:.0f} N    Right sole {load[1]:.0f} N    Other {load[2]:.0f} N',font=font)
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    if proc.wait():raise RuntimeError('Video encoding failed')
session='Walk-and-turn stance-drive actuated trial'
path=site.parent/'events.json'
record=json.loads(path.read_text())
record['events']=[e for e in record['events'] if e['session']!=session]
drive=rows['stance_drive']
record['events'].append(dict(id='walk-turn-drive-impact',session=session,label='First sampled nonsole ground contact during the actuated walk and turn',
    video='walk-turn/actuated.mp4',start_s=round(drive['first_nonsole_s']-.02,2),end_s=drive['first_nonsole_s'],
    first_sampled_nonsole_simulation_time_s=drive['first_nonsole_s'],
    nonsole_contact_forces_N=drive['first_nonsole_surfaces_N'],capture_hz=50,threshold_N=1,
    method='Video time zero shows the first integrated sample at simulation time 0.02 s. Contacts identify load on this rig under gravity; force and impact onset between samples are unknown.'))
record['events'].append(dict(id='walk-turn-drive-travel',session=session,label='Travel and support for the simulated walk and turn',
    video='walk-turn/actuated.mp4',start_s=0,end_s=7.56,target_forward_right_m=drive['target_forward_right_m'],
    realized_forward_right_m=drive['realized_forward_right_m'],qualified=drive['passed'],
    method='Pelvis displacement in meters from initial position to final state. Target directions are mapped into rig forward and dancer-right axes.'))
path.write_text(json.dumps(record,indent=2,ensure_ascii=False)+'\n')
