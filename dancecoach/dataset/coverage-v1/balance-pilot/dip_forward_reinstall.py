"""Fit a forward source on a moving motor plan using the source's own verified standing installation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d

from contact_inverse import plan_forces
from dip_direction_physics import measure_direction
from dip_guided_balance import read
from dip_shared_shoes import fit
from dip_takeoff_clearance import smooth
from equilibrium_stance import installed_commands
from omni_alignment import HERE,run
from omni_replay_guides import digest
from verify_support_transfer import audit
from world_reference import calibrated_head,reference


def execute(job):
    bank,protocol,guide,static,gain,feedforward=job
    n=guide['native']
    src=HERE/n['source']
    trial=HERE/n['trial']
    assert digest(trial/'native-poses.npz')==n['native_trajectory_sha256']
    assert digest(trial/'plan.npz')==n['plan_sha256']
    info=read(static/'report.json')
    rig=Path(info['rig'])
    assert Path(info['source'])==src and digest(src/'motion.npz')==n['original_sha256']
    assert digest(rig/'actuated_model.xml')==n['physics_sha256']
    m=mj.MjModel.from_xml_path(str(rig/'actuated_model.xml'))
    with np.load(src/'motion.npz') as raw:
        t,goal=reference(m,raw['positions_y_up'],read(src/'generation.json')['fps'])
    goal[:,13]=calibrated_head(m,goal,info['head_calibration_chest_local'])
    goal[:,:,2]+=info['installation_vertical_shift_m']
    with np.load(static/'static-fit.npz') as start:
        initial,ctrl=start['qpos'],start['motor_commands']
        np.testing.assert_allclose(start['target_m'],goal[0],atol=1e-7)
    with np.load(trial/'native-poses.npz') as z,np.load(trial/'trajectory.npz') as trace:
        idx=np.rint(t/m.opt.timestep).astype(int)
        np.testing.assert_allclose(z['time_s'][idx],t,atol=1e-8)
        states=z['qpos'][idx]
        loads=trace['load_N'][np.maximum(idx-1,0)]
    with np.load(trial/'plan.npz') as old:
        q=old['qpos'];previous=q.copy()
        motor=old['torque_nm'];previous_ctrl=installed_commands(trial,old)
        pressure=old['desired_pressure_xy']
        np.testing.assert_array_equal(t,old['time_s'])
    if gain:
        correction,_=fit(m,states,goal,loads,gain,None,support='right')
        # Keep the known terminal equilibrium; the final measured errors are still scored.
        correction*=smooth((t[-1]-t)/.35)[:,None]
        for pose,step in zip(q,correction,strict=True):
            mj.mj_integratePos(m,pose,step,1.)
    change=np.zeros(m.nv)
    mj.mj_differentiatePos(m,change,1.,q[0],initial)
    blend=1.-smooth(t/.8)
    for i in np.flatnonzero(blend):
        mj.mj_integratePos(m,q[i],change,blend[i])
    np.testing.assert_allclose(q[0],initial,atol=1e-9,rtol=0)
    q[0]=initial
    after=plan_forces(m,q,t,'right',ctrl,pressure)
    if feedforward:
        before=plan_forces(m,previous,t,'right',previous_ctrl,pressure)
        delta=gaussian_filter1d(after['torque_nm']-before['torque_nm'],1.,axis=0,mode='nearest')
        motor+=delta*(1-blend[:,None])*smooth((t[-1]-t)/.6)[:,None]
    motor+=blend[:,None]*(ctrl-previous_ctrl)
    label='start-only' if not gain else ('correct-effort' if feedforward else 'correct-pose')
    out=bank/'reinstalled-trials'/n['build']/src.name/label
    out.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(out/'plan.npz',time_s=t,qpos=q,torque_nm=motor,initial_ctrl=ctrl,
                        unsupported_root=after['unsupported_root'],desired_pressure_xy=pressure)
    run(rig,src,out,True,False,False,False,False,True,motion_contacts=True,
        head_calibration=info['head_calibration_chest_local'],moving_start=(initial,ctrl,info['installation_vertical_shift_m'],.5),
        prepared_qpos=q,planned_torques=motor)
    record=dict(rig_sha256=n['physics_sha256'],source_sha256=n['original_sha256'],plan_sha256=digest(out/'plan.npz'))
    (out/'check.json').write_text(json.dumps(record,indent=2)+'\n')
    row=dict(build=n['build'],source=n['source'],source_sha256=n['original_sha256'],rig_sha256=n['physics_sha256'],
             parent_trial=n['trial'],parent_native_sha256=n['native_trajectory_sha256'],start=str(static.relative_to(HERE)),
             start_sha256=digest(static/'static-fit.npz'),gain=gain,planner=label,native=audit(out))
    measure_direction(row,'forward',rig,protocol)
    (out/'direction-decision.json').write_text(json.dumps(row,indent=2)+'\n')
    return row


def main(bank,prior,protocol):
    source=read(prior)['rows']
    jobs=[]
    for r in source:
        if r['planner']!='source-corrected prior plan':
            continue
        assert r['native']['action_pass'] and r['direction_pass'] and r['native']['first_pose_violation'] is None
        previous,=[x for x in source if x['build']==r['build'] and x['planner']=='fresh']
        if previous['qualified_start']:
            static=bank/'fresh-peak-start'/r['build']/Path(r['source']).name/'loaded-equilibrium'
            assert digest(static/'native-poses.npz')==previous['start_native_sha256']
        else:
            alternate=read(bank/'large-start24.json')
            assert r['build']=='mri-large' and alternate['qualified'] and alternate['source_sha256']==r['source_sha256']
            static=HERE/alternate['static']
            assert digest(static/'static-fit.npz')==alternate['start_sha256']
        jobs.extend((bank,read(protocol),r,static,gain,effort) for gain,effort in [(0.,False),(.65,False),(.65,True)])
    assert len(jobs)==9
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(execute,jobs))
    (bank/'reinstalled-results.json').write_text(json.dumps(dict(control_sha256=digest(prior),protocol_sha256=digest(protocol),rows=rows),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bank',type=Path)
    parser.add_argument('protocol',type=Path)
    a=parser.parse_args()
    b=a.bank.resolve()
    main(b,b/'three-rig-physics.json',a.protocol)
