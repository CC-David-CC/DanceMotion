"""Hold a fitted balance starting pose under gravity with its constant internal motor efforts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from dip_guided_balance import read
from omni_alignment import HERE
from omni_replay_guides import digest
from pose_admission import first_pose_violation
from world_reference import BODIES, calibrated_head, reference


def hold(row):
    native=row['native']
    folder=HERE/native['trial']
    info=read(folder/'report.json')
    src=Path(info['source'])
    xml=Path(info['rig'])/'actuated_model.xml'
    plan=folder/'plan.npz'
    assert digest(xml)==native['physics_sha256'] and digest(plan)==native['plan_sha256']
    assert digest(src/'motion.npz')==native['original_sha256']
    m=mj.MjModel.from_xml_path(str(xml))
    assert m.jnt_type[0]==mj.mjtJoint.mjJNT_FREE and not m.nmocap and not m.neq
    d=mj.MjData(m)
    ids=[m.body('body_'+b).id for b in BODIES]
    with np.load(src/'motion.npz') as archive:
        _,world=reference(m,archive['positions_y_up'],read(src/'generation.json')['fps'])
    world[:,13]=calibrated_head(m,world,info['head_calibration_chest_local'])
    target=world[0].copy()
    target[:,2]+=info['installation_vertical_shift_m']
    with np.load(plan) as fitted:
        d.qpos[:]=fitted['qpos'][0]
        d.ctrl[:]=fitted['initial_ctrl']
    floor=m.geom('floor').id
    n=round(2/m.opt.timestep)
    times=np.arange(n+1)*m.opt.timestep
    np.testing.assert_allclose(times[-1],2.)
    poses=np.empty((n+1,m.nq))
    joints=np.empty((n+1,len(ids),3))
    loads=np.zeros((n,3))
    wrench=np.empty(6)
    peak_effort=0.
    mj.mj_forward(m,d)
    poses[0],joints[0]=d.qpos,d.xpos[ids]
    for i in range(n):
        mj.mj_step(m,d)
        assert not np.any(d.qfrc_actuator[:6]) and not np.any(d.xfrc_applied) and not np.any(d.qfrc_applied)
        peak_effort=max(peak_effort,float(np.max(abs(d.actuator_force)/m.actuator_forcerange[:,1])))
        for j,contact in enumerate(d.contact):
            if floor not in contact.geom:
                continue
            geom=next(int(g) for g in contact.geom if g!=floor)
            name=m.geom(geom).name
            idx=0 if name.startswith('sole_left') else 1 if name.startswith('sole_right') else 2
            mj.mj_contactForce(m,d,j,wrench)
            loads[i,idx]+=wrench[0]
        mj.mj_kinematics(m,d)
        poses[i+1],joints[i+1]=d.qpos,d.xpos[ids]
    err=1000*np.linalg.norm(joints-target,axis=2)
    violation=first_pose_violation(m,mj.MjData(m),poses,times)
    bilateral=(loads[:,:2].min(1)>0)&(loads[:,2]==0)
    np.testing.assert_allclose(err[0].max(),10*row['installation']['fit_peak_cm'],atol=1e-6)
    out=folder/'starting-hold'
    out.mkdir(exist_ok=True)
    trace=out/'native.npz'
    np.savez_compressed(trace,time_s=times,qpos=poses,joints=joints,load_N=loads,target=target,motor_ctrl=d.ctrl)
    return dict(build=native['build'],source=native['source'],source_sha256=native['original_sha256'],
                rig_sha256=native['physics_sha256'],plan_sha256=native['plan_sha256'],native=str(trace.relative_to(HERE)),
                native_sha256=digest(trace),duration_s=times[-1],timestep_ms=m.opt.timestep*1000,steps=n,
                both_shoes_loaded_steps=int(bilateral.sum()),min_left_right_N=loads[:,:2].min(0).tolist(),
                peak_motor_capacity_fraction=peak_effort,first_pose_violation=violation,
                initial_error_mm=float(err[0].max()),max_error_mm=float(err.max()),final_error_mm=float(err[-1].max()),
                max_motion_mm=float(1000*np.linalg.norm(joints-joints[0],axis=2).max()),
                standing_pass=bool(bilateral.all() and violation is None and err.max()<10 and peak_effort<=1))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('bank',type=Path)
    root=p.parse_args().bank/'physics'
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(hold,read(root/'contact-guide-fitted-start.json')))
    result=dict(task="Hold only the first generated pose for two seconds with constant fitted motor inputs.",
                guide="One loaded shoe shape per side from the rig's qualified double-support stance.",rows=rows)
    (root/'starting-hold.json').write_text(json.dumps(result,indent=2)+'\n')
    print([(r['build'],r['standing_pass'],r['max_error_mm'],r['max_motion_mm']) for r in rows])
