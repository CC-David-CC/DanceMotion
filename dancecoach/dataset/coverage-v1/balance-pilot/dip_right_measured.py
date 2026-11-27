"""Drive a right-foot DiP target with joint motors using the independently recorded right-foot support motion."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from contact_inverse import MissingTerminalEquilibrium, plan_forces, terminal_equilibrium
from dip_guided_balance import read, register_seed
from dart_double_support import enforce_ranges
from equilibrium_stance import static_fit
from dip_shared_shoes import fit
from omni_alignment import HERE, MOTION, run
from omni_replay_guides import digest
from verify_support_transfer import audit
from world_reference import BODIES, calibrated_head, reference


def driver(arguments):
    src,build,rig,correct,installed,loaded_pose_file=arguments
    folder=src.parents[1]/'physics'/build/src.name/('right-guide-shared-shoes' if correct else 'right-guide-control')
    if installed:
        folder=folder.with_name(folder.name+"-installed")
    folder.mkdir(parents=True,exist_ok=True)
    ref=read(HERE/'solved-guides/lineage.json')['right_control']
    guide=MOTION/ref['trial']
    assert digest(guide/'motion.npz')==ref['realized_sha256']
    assert digest(guide/'actuated_model.xml')==ref['rig_sha256']
    old=mj.MjModel.from_xml_path(str(guide/'actuated_model.xml'))
    m=mj.MjModel.from_xml_path(str(rig/'actuated_model.xml'))
    assert m.opt.timestep==.0005 and m.names==old.names
    for field in ['jnt_type','jnt_axis','jnt_qposadr','actuator_trnid','actuator_gear']:
        np.testing.assert_array_equal(getattr(m,field),getattr(old,field))
    replay=read(src.parents[1]/'model-replay.json')
    source_hash=digest(src/'motion.npz')
    assert any(r['clip']==str(src.relative_to(src.parents[1])) and r['sha256']==source_hash for r in replay['rows'])
    assert str(src.relative_to(HERE)) in read(src.parents[1]/'screen.json')['candidates']
    neutral=read(HERE/'omni-alignment/neutral-head.json')['neutral_ray']
    with np.load(src/'motion.npz') as z:
        times,target=reference(m,z['positions_y_up'],read(src/'generation.json')['fps'])
    target[:,13]=calibrated_head(m,target,neutral)
    with np.load(HERE/'dip-feedback-guides/standing-prefix/calibrated.npz') as z:
        clock=z['time_s'][np.minimum(20+np.arange(len(times)),len(z['time_s'])-1)]
    with np.load(guide/'motion.npz') as archive:
        native_time=archive['time_s']
        query=native_time[0]+clock
        idx=np.clip(np.searchsorted(native_time,query,side='right')-1,0,len(native_time)-2)
        alpha=(query-native_time[idx])/(native_time[idx+1]-native_time[idx])
        assert np.all((alpha>=-1e-8)&(alpha<=1+1e-8))
        a=alpha[:,None]
        physical=archive['realized_qpos']
        q=physical[idx].copy()
        velocity=np.zeros(old.nv)
        for k,i in enumerate(idx):
            mj.mj_differentiatePos(old,velocity,1.,physical[i],physical[i+1])
            mj.mj_integratePos(old,q[k],velocity,alpha[k])
        loads=(1-a)*archive['ground_normal_N_left_right_other'][idx]+a*archive['ground_normal_N_left_right_other'][idx+1]
        torque=(1-a)*archive['actuator_force_nm'][idx]+a*archive['actuator_force_nm'][idx+1]
    support=m.body('body_right_ankle').id
    d=mj.MjData(m)
    original=mj.MjData(old)
    scale=m.qpos0[2]/old.qpos0[2]
    # Carry the measured world path of the stance ankle onto the resized skeleton.
    # Keep the vertical contact offset of the scaled mesh and let it compress under native load.
    for pose in q:
        original.qpos[:]=pose
        mj.mj_kinematics(old,original)
        d.qpos[:]=pose
        mj.mj_kinematics(m,d)
        pose[:3]+=scale*original.xpos[support]-d.xpos[support]
    torque*=scale*m.body_mass.sum()/old.body_mass.sum()
    shift,_,_=register_seed(m,q,target)
    target[:,:,2]+=shift
    if correct:
        delta,placement=fit(m,q,target,loads,.45,13.5,support='right')
        for pose,change in zip(q,delta,strict=True):
            mj.mj_integratePos(m,pose,change,1.)
    else:
        placement=np.zeros((3,3))
    result=dict(build=build,source=str(src.relative_to(HERE)),source_sha256=source_hash,donor_sha256=ref['realized_sha256'],
                fit_generated=correct,torque_scale=scale*m.body_mass.sum()/old.body_mass.sum())
    if installed:
        joints=[m.joint(i) for i in range(1,m.njnt) if m.jnt_limited[i]]
        for pose in q:
            enforce_ranges(m,pose,joints)
        with np.load(loaded_pose_file) as z:
            loaded=z['qpos'][0]
        endpoints=[]
        velocities=[]
        for k in (0,-1):
            fixed,_,details=static_fit(m,q[k],target[k],True,loaded)
            details['endpoint']=k
            endpoints.append(details)
            velocity=np.zeros(m.nv)
            mj.mj_differentiatePos(m,velocity,1.,q[k],fixed)
            velocities.append(velocity)
        for i,t in enumerate(times):
            edge=min(t,times[-1]-t)
            if edge<.5:
                a=edge/.5
                taper=1-a**3*(10-15*a+6*a*a)
                mj.mj_integratePos(m,q[i],velocities[int(t>.5)],taper)
        result['installation']=endpoints
    try:
        q[0],initial=terminal_equilibrium(m,q[0])
        q[-1],terminal=terminal_equilibrium(m,q[-1])
    except MissingTerminalEquilibrium as exc:
        result['rejection']=str(exc)
    else:
        taper=np.clip((times-times[-1]+.6)/.3,0,1)
        taper=taper**3*(10-15*taper+6*taper*taper)
        torque=(1-taper[:,None])*torque+taper[:,None]*terminal
        estimate=plan_forces(m,q,times,'right',initial)
        np.savez_compressed(folder/'plan.npz',time_s=times,qpos=q,initial_ctrl=initial,torque_nm=torque,
                            guide_time_s=query,support_phase_xy_yaw=placement,unsupported_root=estimate['unsupported_root'])
        run(rig,src,folder,True,False,False,False,False,True,motion_contacts=True,head_calibration=neutral,
            prepared_qpos=q,planned_torques=torque,moving_start=(q[0],initial,shift,.4))
        hashes=dict(rig_sha256=digest(rig/'actuated_model.xml'),source_sha256=source_hash,plan_sha256=digest(folder/'plan.npz'))
        (folder/'check.json').write_text(json.dumps(hashes,indent=2)+'\n')
        result['native']=audit(folder)
    (folder/'decision.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('bank',type=Path)
    p.add_argument('--clip',required=True)
    p.add_argument('--install',action='store_true')
    a=p.parse_args()
    bank=a.bank.resolve()
    ref=read(HERE/'dip-prompt-5a0bacb06e4816259c10/physics/qualified-1ms-500us.json')
    rigs={r['build']:Path(read(HERE/r['native']['trial']/'report.json')['rig']) for r in ref}
    starts={r['build']:HERE/r['native']['trial']/'plan.npz' for r in ref if r['native']['source'].endswith('261140052-1')}
    src=bank/'right-stance'/a.clip
    if str(src.relative_to(HERE)) not in read(bank/'screen.json')['candidates']:
        p.error(f'The full-clip source gates did not admit {src.name}')
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(driver,[(src,b,rig,fit_source,a.install,starts[b]) for fit_source in [False,True] for b,rig in rigs.items()]))
    tag='-installed' if a.install else ''
    (bank/'physics'/f'{a.clip}-right-guide{tag}.json').write_text(json.dumps(rows,indent=2)+'\n')
    print([(r['build'],r['fit_generated'],r.get('native',{}).get('max_source_error_cm'),r.get('rejection')) for r in rows])
