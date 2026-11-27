"""Compare the source wrist vector with forward kinematics and the integrated pose."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from body_size import baseline_equivalent_pose
from run_standing_suite import measure

root=Path(__file__).resolve().parent
bank=root/'standing-set/frozen-bank-01/right-wave-261125714'
source=np.load(bank/'motion.npz')['positions_y_up']
source_times=np.arange(len(source))/20
lateral=source[0,2]-source[0,1]
lateral[1]=0
lateral/=np.linalg.norm(lateral)
up=np.array([0.,1.,0.])
basis=np.stack((lateral,up,np.cross(lateral,up)))
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--torso-compensation',type=float)
comp=parser.parse_args().torso_compensation
stem='wave-wrist-diagnosis' if comp is None else 'wave-torso-compensation'
runs=[]
for folder in sorted(bank.glob('*d675*thigh1.1*quadratic-lean')):
    variant=folder.name.split('d675-')[1]
    if comp is None and variant.startswith('torso-comp'): continue
    if comp is not None and not variant.startswith(('arm-gravity-',f'torso-comp{comp:g}-arm-gravity-')): continue
    report=json.loads((folder/'report.json').read_text())
    model=mj.MjModel.from_xml_path(str(folder/'actuated_model.xml'))
    data=mj.MjData(model)
    with np.load(folder/'motion.npz') as a:
        times=a['time_s']
        measured=a['positions_y_up']
        targets=a['targets_qpos']
        realized=a['realized_qpos']
        loads=a['ground_normal_N_left_right_other']
    keep=times<=source_times[-1]
    t=times[keep]
    desired=np.zeros((len(t),3))
    for proximal,distal in ((17,19),(19,21)):
        bone=(source[:,distal]-source[:,proximal])@basis.T
        v=np.stack([np.interp(t,source_times,c) for c in bone.T],axis=1)
        length=np.linalg.norm(measured[keep,distal]-measured[keep,proximal],axis=1).mean()
        desired+=v*length/np.linalg.norm(v,axis=1)[:,None]
    indices=[]
    for name,n in [('shoulder',4),('elbow',1)]:
        start=int(model.joint('joint_right_'+name).qposadr[0])
        indices.extend(range(start,start+n))
    def wrist(q):
        data.qpos[:]=q
        mj.mj_forward(model,data)
        vector=data.body('body_right_wrist').xpos-data.body('body_right_shoulder').xpos
        return vector[[0,2,1]]*[1,1,-1]
    command=[]
    on_body=[]
    for q,target in zip(realized[keep],targets[keep]):
        neutral=model.qpos0.copy()
        neutral[indices]=target[indices]
        command.append(wrist(neutral))
        mixed=q.copy()
        mixed[indices]=target[indices]
        on_body.append(wrist(mixed))
    command=np.array(command)
    on_body=np.array(on_body)
    actual=measured[keep,21]-measured[keep,17]
    np.testing.assert_allclose([wrist(q) for q in realized[keep]],actual,atol=1e-7)
    def error(a,b): return float(100*np.linalg.norm(a-b,axis=1).mean())
    if comp is not None or variant.startswith(('arm-gravity','arms1.75x-')):
        np.savez_compressed(folder/'wrist-diagnosis.npz',time_s=t,target=desired,neutral_command=command,
                            command_on_body=on_body,realized=actual)
    total=error(desired,actual)
    np.testing.assert_allclose(total,100*report['reach']['mean_wrist_error_m'][1])
    support=(loads[:,2]==0)&(loads[:,:2].sum(axis=1)>0)
    movement=measure('right-wave',baseline_equivalent_pose(measured,.9,1.05))
    runs.append(dict(trial=folder.name,source_to_neutral_command_cm=error(desired,command),
                     neutral_to_carried_command_cm=error(command,on_body),source_to_carried_command_cm=error(desired,on_body),
                     carried_command_to_realized_cm=error(on_body,actual),source_to_realized_cm=total,
                     tracking_samples=len(t),sole_only_frames=int(support.sum()),motion_frames=len(times),movement=movement,
                     qualified=bool(support.all() and movement['in_place'] and movement['action_pass'])))
(root.parent/'site/6'/(stem+'.json')).write_text(json.dumps(dict(
    units='Mean Euclidean separation of shoulder-relative right wrist vectors, cm. Distances do not add.',
    method='Source arm segments normalized to rig lengths, initial facing frame, native time. Sampled commands precede the integrated pose by one 1 ms step. Neutral command applies commanded arm joints to upright rig. Carried command applies them to realized torso.',
    trials=runs),indent=2)+'\n')
for r in runs:
    print(r['trial'].split('d675-')[1].split('body0.9')[0],r['qualified'],r['movement']['half_excursions'],*[round(r[k],2) for k in ('source_to_neutral_command_cm','source_to_carried_command_cm','carried_command_to_realized_cm','source_to_realized_cm')])
