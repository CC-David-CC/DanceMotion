"""Bilateral heel-rise development trial on the free-root model with bounded internal motors."""
import hashlib
import json
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

from check_heel_rise import bank, geom_vertices
sys.path.insert(0, str(bank.parents[2] / "tools/mujoco_step36"))
from posture_control import GAINS


def ramp(t, start, duration):
    x = np.clip((t-start)/duration, 0., 1.)
    return x*x*(3-2*x)


def run(scale, arm):
    rig = bank / "raise-left" / (
        f"standing-controller-50hz-d450-arm-gravity-body{scale}-arm{arm}-scaled-gains-reach-aware-ankles"
    ) / "actuated_model.xml"
    model = mj.MjModel.from_xml_path(str(rig))
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    weight = model.body_mass.sum()*9.81
    target = model.qpos0.copy()
    error = np.zeros(model.nv)
    dofs, gains = [], []
    for motor in range(model.nu):
        joint, axis = model.actuator(motor).name.removeprefix('torque_').rsplit('_', 1)
        dofs.append(model.joint('joint_'+joint).dofadr[0] + int(axis))
        gains.append(GAINS[joint.split('_')[-1]][0] * scale**4)
    assert min(dofs) >= 6
    sides = ('left', 'right')
    ankles = [model.body('body_'+s+'_ankle').id for s in sides]
    toes = [model.body('body_'+s+'_mtp').id for s in sides]
    motors = [model.actuator('torque_'+s+'_ankle_0').id for s in sides]
    toe_motors = [model.actuator("torque_"+s+"_mtp_0").id for s in sides]
    ankle_q = [model.joint("joint_"+s+"_ankle").qposadr[0] for s in sides]
    heels = [model.geom(f'sole_{s}_section_00').id for s in sides]
    floor = model.geom('floor').id
    sections = {model.geom(f'sole_{s}_section_{i:02}').id:(j,i) for j,s in enumerate(sides) for i in range(6)}
    pelvis = model.body('body_pelvis').id
    start_y = data.subtree_com[pelvis, 1]
    goal_y = data.xpos[toes,1].mean() + .018*scale
    trace, poses, velocities, loads, targets = [], [], [], [], []
    for tick in range(7000):
        t = data.time
        lean = ramp(t,.4,1.5) - ramp(t,4.9,1.5)
        rise = ramp(t,1.6,1.1) - ramp(t,4.,1.1)
        desired_y = start_y + lean*(goal_y-start_y)
        mj.mj_subtreeVel(model, data)
        com = data.subtree_com[pelvis]
        cop = com[1] + 1.6*(com[1]-desired_y) + .65*data.subtree_linvel[pelvis,1]
        angle = np.deg2rad(30)*rise
        for side in sides:
            target[model.joint(f'joint_{side}_mtp').qposadr[0]] = angle
        mj.mj_differentiatePos(model,error,1.,data.qpos,target)
        data.ctrl[:] = gains*error[dofs]
        data.ctrl[motors] = -.5*weight*(cop-data.xpos[ankles,1])
        data.ctrl[motors] += rise * 160 * scale**4 * (-angle - data.qpos[ankle_q])
        data.ctrl[toe_motors] = (1-rise)*data.ctrl[toe_motors] - rise*.5*weight*(cop-data.xpos[toes,1])
        mj.mj_step(model,data)
        if tick%20 != 19:
            continue
        mj.mj_forward(model,data)
        load = np.zeros((2,6))
        other = 0.
        for contact_id, c in enumerate(data.contact):
            if floor not in c.geom:
                continue
            wrench = np.zeros(6)
            mj.mj_contactForce(model,data,contact_id,wrench)
            geom = c.geom[1] if c.geom[0]==floor else c.geom[0]
            if geom in sections:
                load[sections[geom]] += wrench[0]
            else:
                other += wrench[0]
        trace.append([data.time,*[geom_vertices(model,data,g)[:,2].min() for g in heels],
                      data.qpos[2],data.subtree_com[pelvis,1],desired_y,other])
        loads.append(load)
        poses.append(data.qpos.copy())
        velocities.append(data.qvel.copy())
        targets.append(angle)
    out = bank / 'powered-heel-rise' / 'forefoot-feedback' / str(scale)
    out.mkdir(parents=True, exist_ok=True)
    trace = np.array(trace)
    loads = np.array(loads)
    hold = (trace[:,0]>=2.8)&(trace[:,0]<=3.9)
    np.savez_compressed(out/'rollout.npz',time_s=trace[:,0], heel_z_m=trace[:,1:3], pelvis_z_m=trace[:,3],
                        com_y_m=trace[:,4], requested_com_y_m=trace[:,5], nonsole_floor_N=trace[:,6],
                        sole_section_load_N=loads, realized_qpos=poses, realized_qvel=velocities, requested_mtp_rad=targets)
    result = dict(rig=str(rig.relative_to(bank)),rig_sha256=hashlib.sha256(rig.read_bytes()).hexdigest(),
                  weight_N=weight,hold_min_heel_mm=(trace[hold,1:3].min(0)*1000).tolist(),
                  final_heel_mm=(trace[-1,1:3]*1000).tolist(),min_pelvis_height_m=trace[:,3].min(),
                  max_nonsole_floor_N=trace[:,6].max(),hold_min_toe_load_N=loads[hold,:,4:].sum(2).min(0).tolist())
    (out/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)


if __name__ == '__main__':
    for scale, arm in ((.9,1.05),(1.1,.95)):
        run(scale,arm)
