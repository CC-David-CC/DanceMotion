"""Separate the generated wrist height, commanded arm pose on the realized torso, and realized height."""
import hashlib
import json
from pathlib import Path
import mujoco
import numpy as np

here=Path(__file__).resolve().parent
rows=[]
for source in json.loads((here/'basic-suite-audit-reach-aware-ankles.json').read_text()):
    if not source['qualified']:
        continue
    clip=here/source['clip']
    motion=clip/'motion.npz'
    assert hashlib.sha256(motion.read_bytes()).hexdigest()==source['source_sha256']
    with np.load(motion) as data:
        generated=data['positions_y_up']
    for trial in source['trials']:
        scale,arms=trial['scale'],trial['arm_ratio']
        folder=clip/f'standing-controller-50hz-d450-arm-gravity-body{scale}-arm{arms}-scaled-gains-reach-aware-ankles'
        model=mujoco.MjModel.from_xml_path(str(folder/'actuated_model.xml'))
        data=mujoco.MjData(model)
        with np.load(folder/'motion.npz') as run:
            times=run['time_s']
            real=run['realized_qpos']
            command=run['targets_qpos']
            joints=run['positions_y_up']
        for i,side in enumerate(('left','right')):
            ids=np.array([16,18,20])+i
            names=[f'{side}_{part}' for part in ('shoulder','elbow','wrist')]
            bodies=[model.body('body_'+n).id for n in names]
            # Match each generated segment to this dancer's simulated segment length.
            valid=times<=(len(generated)-1)/20
            ts=times[valid]
            sampled=np.array([np.interp(ts,np.arange(len(generated))/20,c) for c in generated[:,ids].reshape(len(generated),9).T]).T.reshape(-1,3,3)
            bones=np.diff(sampled,axis=1)
            lengths=np.linalg.norm(np.diff(joints[:,ids],axis=1),axis=2).mean(axis=0)
            target=(bones[:,:,1]/np.linalg.norm(bones,axis=2)*lengths).sum(axis=1)
            columns=[]
            for name in names[:2]:
                j=model.joint('joint_'+name)
                address=int(j.qposadr[0])
                width=4 if j.type[0]==mujoco.mjtJoint.mjJNT_BALL else 1
                columns.extend(range(address,address+width))
            requested=[]
            upright_segments=[]
            realized=joints[valid,ids[2],1]-joints[valid,ids[0],1]
            for t,q in enumerate(real[valid]):
                data.qpos[:]=q
                mujoco.mj_kinematics(model,data)
                assert abs(data.xpos[bodies[2],2]-data.xpos[bodies[0],2]-realized[t])<1e-6
                data.qpos[columns]=command[t,columns]
                mujoco.mj_kinematics(model,data)
                requested.append(data.xpos[bodies[2],2]-data.xpos[bodies[0],2])
                data.qpos[:]=model.qpos0
                data.qpos[columns]=command[t,columns]
                mujoco.mj_kinematics(model,data)
                upright_segments.append(np.diff(data.xpos[bodies,2]))
            upright_segments=np.asarray(upright_segments)
            upright=upright_segments.sum(axis=1)
            requested=np.asarray(requested)
            peak=int(np.argmax(target))
            rows.append(dict(skill=source['skill'],source=source['clip'],scale=scale,side=side,ticks=len(ts),
                             time_at_generated_peak_s=float(ts[peak]),
                             upright_command_peak_sample_cm=float(100*upright[peak]),
                             source_minus_upright_segments_at_peak_cm=(100*(bones[peak,:,1]/np.linalg.norm(bones[peak],axis=1)*lengths-upright_segments[peak])).tolist(),
                             upright_to_actual_torso_rms_cm=float(100*np.sqrt(np.mean((upright-requested)**2))),
                             at_generated_peak_cm=(100*np.array([target[peak],requested[peak],realized[peak]])).tolist(),
                             generated_to_command_rms_cm=float(100*np.sqrt(np.mean((target-requested)**2))),
                             command_to_realized_rms_cm=float(100*np.sqrt(np.mean((requested-realized)**2)))))
assert len(rows)==20
(here/'basic-wrist-height-decomposition.json').write_text(json.dumps(dict(height_order=['generated','arm command on realized torso','realized'],rows=rows),indent=2)+'\n')
for r in rows:
    if r['skill']=='raise-'+r['side'] or (r['skill']=='right-wave' and r['side']=='right'):
        print(r['skill'],r['scale'],np.round(r['at_generated_peak_cm'],1),round(r['generated_to_command_rms_cm'],1),round(r['command_to_realized_rms_cm'],1))
