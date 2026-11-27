"""Apply source-driven corrections to a physically executed balance with its original feed-forward torques."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from contact_inverse import plan_forces
from dip_guided_balance import read, register_seed, track
from omni_alignment import HERE, run
from omni_replay_guides import digest
from verify_support_transfer import ROOT, audit
from world_reference import BODIES, calibrated_head, reference


def transfer(job):
    bank,row,parent,guide,correct=job
    src=HERE/row['source']
    donor=HERE/parent['trial']
    rig=Path(read(donor/'report.json')['rig'])
    xml=rig/'actuated_model.xml'
    assert digest(xml)==row['rig_sha256']==parent['physics_sha256']
    assert digest(src/'motion.npz')==row['source_sha256']
    assert digest(donor/'native-poses.npz')==parent['native_trajectory_sha256'] and parent['prepared_pass']
    assert digest(donor/'plan.npz')==parent['plan_sha256']
    m=mj.MjModel.from_xml_path(str(xml))
    with np.load(guide) as z:
        clock=z['guide_time_s']
        neutral=z['neutral']
    # The controller can start from its verified rest state only on the uncropped source clock.
    assert clock[0]==0
    with np.load(src/'motion.npz') as raw:
        t,target=reference(m,raw['positions_y_up'],read(src/'generation.json')['fps'])
    target[:,13]=calibrated_head(m,target,neutral)
    with np.load(donor/'native-poses.npz') as native:
        idx=np.rint(clock/m.opt.timestep).astype(int)
        np.testing.assert_allclose(native['time_s'][idx],clock,atol=1e-9)
        measured=native['qpos'][idx]
    with np.load(donor/'plan.npz') as z:
        idx=np.minimum(np.arange(len(clock)),len(z['time_s'])-1)
        np.testing.assert_allclose(z['time_s'][idx],clock,atol=1e-9)
        q=z['qpos'][idx]
        torque=z['torque_nm'][idx]
        pressure=z['desired_pressure_xy'][idx]
        # Repeated final frames have zero planned velocity and constant terminal torque.
    with np.load(donor.parent/'loaded-equilibrium/static-fit.npz') as z:
        initial_ctrl=z['motor_commands']
        np.testing.assert_allclose(z['qpos'],q[0],atol=1e-12,rtol=0)
    shift,yaw,offset=register_seed(m,measured,target)
    q[:,:3]=yaw.apply(q[:,:3])+[*offset,0.]
    q[:,3:7]=(yaw*Rotation.from_quat(q[:,3:7],scalar_first=True)).as_quat(scalar_first=True)
    pressure=yaw.apply(np.c_[pressure,np.zeros(len(pressure))])[:,:2]+offset
    target[:,:,2]+=shift
    ids=[m.body('body_'+name).id for name in BODIES]
    delta=np.zeros((len(q),m.nv))
    if correct:
        desired=track(m,measured,target,t,ids,support_fit=True)
        for i in range(len(q)):
            mj.mj_differentiatePos(m,delta[i],1.,measured[i],desired[i])
        delta=gaussian_filter1d(delta,1.,axis=0,mode='nearest')
        u=np.clip(t/.5,0,1)
        scale=u**3*(10-15*u+6*u*u)
        for i in range(len(q)):
            mj.mj_integratePos(m,q[i],delta[i],scale[i])
    # Save a separate feasibility calculation. The applied reference torques are the donor's.
    estimates=plan_forces(m,q,t,'left',initial_ctrl,pressure)
    fraction=np.max(abs(torque)/m.actuator_forcerange[:,1])
    assert fraction<=1.000001
    out=bank/'physics'/row['build']/src.name/('donor-effort-corrected' if correct else 'donor-effort-control')
    out.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(out/'plan.npz',time_s=t,qpos=q,guide_time_s=clock,torque_nm=torque,
                        initial_ctrl=initial_ctrl,estimated_torque_nm=estimates['torque_nm'],
                        unsupported_root=estimates['unsupported_root'],source_fit_delta=delta,desired_pressure_xy=pressure)
    run(rig,src,out,True,False,False,False,False,True,motion_contacts=True,head_calibration=neutral,
        moving_start=(q[0],initial_ctrl,shift,read(donor/'report.json')['loaded_start_transition_s']),
        prepared_qpos=q,planned_torques=torque)
    identity=dict(rig_sha256=digest(xml),source_sha256=digest(src/'motion.npz'),plan_sha256=digest(out/'plan.npz'))
    (out/'check.json').write_text(json.dumps(identity,indent=2)+'\n')
    return dict(build=row['build'],fit_generated=correct,donor_plan_sha256=parent['plan_sha256'],
                donor_native_sha256=parent['native_trajectory_sha256'],peak_feedforward_capacity_fraction=float(fraction),
                native=audit(out))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('bank',type=Path)
    p.add_argument('--all-sources',action='store_true',help='Run the same source-corrected controller on every passing proposal')
    args=p.parse_args()
    bank=args.bank.resolve()
    guide=HERE/'dip-feedback-guides/standing-prefix/left-rig.npz'
    assert digest(guide)==read(bank/'request.json')['rig_reference_sha256']
    parents={r['build']:r for r in read(ROOT/'verified-terminal-effort.json')}
    selected=read(bank/'physics/verification.json')
    jobs=[]
    rows=[]
    if args.all_sources:
        existing=read(bank/'physics/donor-effort-comparison.json')
        rows=[r for r in existing if r['fit_generated']]
        covered={(r['build'],r['native']['source']) for r in rows}
        for r in rows:
            n=r['native']
            assert digest(HERE/n['trial']/'native-poses.npz')==n['native_trajectory_sha256']
            assert digest(HERE/n['source']/'motion.npz')==n['original_sha256']
        for src in read(bank/'screen.json')['candidates']:
            for rig in selected:
                if (rig['build'],src) in covered:
                    continue
                row=dict(rig,source=src,source_sha256=digest(HERE/src/'motion.npz'))
                jobs.append((bank,row,parents[row['build']],guide,True))
        filename='donor-effort-all-sources.json'
    else:
        jobs=[(bank,r,parents[r['build']],guide,correct) for r in selected for correct in (False,True)]
        filename='donor-effort-comparison.json'
    if jobs:
        with ProcessPoolExecutor(max_workers=min(6,len(jobs))) as pool:
            rows.extend(pool.map(transfer,jobs))
    (bank/'physics'/filename).write_text(json.dumps(rows,indent=2)+'\n')
    print([(r['build'],r['fit_generated'],r['native']['max_source_error_cm']) for r in rows])
