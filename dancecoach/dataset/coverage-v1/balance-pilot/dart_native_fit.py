"""Measure the source-to-plan and plan-to-physical errors on the original MuJoCo clock."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from omni_alignment import HERE
from world_reference import BODIES, calibrated_head, reference, sample


def peak(error, times):
    size=np.linalg.norm(error,axis=-1)
    k,j=np.unravel_index(size.argmax(),size.shape)
    return dict(cm=float(100*size[k,j]),joint=BODIES[j],time_s=float(times[k]))


def measure(row):
    folder=HERE/row['trial']
    report=json.loads((folder/'report.json').read_text())
    model=mj.MjModel.from_xml_path(str(Path(report['rig'])/'actuated_model.xml'))
    src=HERE/row['source']
    rate=json.loads((src/'generation.json').read_text())['fps']
    with np.load(src/'motion.npz') as f:
        clock,target=reference(model,f['positions_y_up'],rate)
    target[:,13]=calibrated_head(model,target,report['head_calibration_chest_local'])
    target[:,:,2]+=report['installation_vertical_shift_m']
    with np.load(folder/'native-poses.npz') as f:
        real_poses,times=f['qpos'],f['time_s']
    with np.load(folder/'plan.npz') as f:
        planned=f['qpos']
    ids=[model.body('body_'+n).id for n in BODIES]
    measured=mj.MjData(model)
    planned_data=mj.MjData(model)
    goal=sample(clock,target,times)
    command=np.empty_like(goal)
    actual=np.empty_like(goal)
    velocities=np.zeros((len(planned),model.nv))
    for i in range(len(planned)-1):
        mj.mj_differentiatePos(model,velocities[i],1/rate,planned[i],planned[i+1])
    for k,t in enumerate(times):
        j=min(int(t*rate),len(planned)-1)
        planned_data.qpos[:]=planned[j]
        mj.mj_integratePos(model,planned_data.qpos,velocities[j],t-clock[j])
        mj.mj_kinematics(model,planned_data)
        measured.qpos[:]=real_poses[k]
        mj.mj_kinematics(model,measured)
        command[k]=planned_data.xpos[ids]
        actual[k]=measured.xpos[ids]
    with np.load(folder/'trajectory.npz') as f:
        idx=np.rint(f['time_s']/model.opt.timestep).astype(int)
        np.testing.assert_allclose(command[idx],f['command'],atol=1e-8)
        np.testing.assert_allclose(actual[idx],f['actual'],atol=1e-8)
    fit=goal-command
    motor=command-actual
    total=goal-actual
    np.testing.assert_allclose(fit+motor,total,atol=1e-12)
    k,j=np.unravel_index(np.linalg.norm(total,axis=-1).argmax(),total.shape[:2])
    overall=peak(total,times)
    np.testing.assert_allclose(overall['cm'],row['peak_error_cm'],atol=1e-7)
    return dict(build=row['build'],trial=row['trial'],source_sha256=row['source_sha256'],
                rig_sha256=row['rig_sha256'],overall=overall,fit_peak=peak(fit,times),motor_peak=peak(motor,times),
                final_cm=row['final_error_cm'],fit_vector_at_total_peak_cm=(100*fit[k,j]).tolist(),
                motor_vector_at_total_peak_cm=(100*motor[k,j]).tolist(),qualified=row['qualified'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment',type=Path)
    experiment=parser.parse_args().experiment
    rows=json.loads(experiment.read_text())
    summary=[measure(r) for r in rows if 'trial' in r]
    dest=experiment.parent/'native-fit'
    dest.mkdir(exist_ok=True)
    (dest/experiment.name).write_text(json.dumps(summary,indent=2)+'\n')
