"""Repeat a generated balance with contact-preserving corrections from the preceding physical attempt."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from contact_inverse import plan_forces, terminal_equilibrium
from dart_double_support import enforce_ranges
from equilibrium_stance import installed_commands
from dip_guided_balance import read
from omni_alignment import HERE, run
from omni_replay_guides import digest
from verify_support_transfer import audit
from world_reference import BODIES, calibrated_head, reference


def contact_offsets(errors,loads):
    offsets=[]
    for side in range(2):
        supported=loads[:,side]>10.
        if not supported.any():
            raise ValueError('Missing support phase')
        xy=errors[supported][:,[7+side,10+side],:2].reshape(-1,2)
        offsets.append((xy.min(0)+xy.max(0))/2)
    return np.array(offsets)


def corrections(m,states,target,loads,gain,tilt_limit,support='left'):
    d=mj.MjData(m)
    ids=[m.body('body_'+name).id for name in BODIES]
    feet=ids[7:9]
    errors=[]
    for q,goal in zip(states,target,strict=True):
        d.qpos[:]=q
        mj.mj_kinematics(m,d)
        errors.append(goal-d.xpos[ids])
    errors=np.array(errors)
    placement=contact_offsets(errors,loads)
    toe_dofs=[m.joint('joint_'+side+'_mtp').dofadr[0] for side in ('left','right')]
    dofs=np.setdiff1d(np.arange(m.nv),toe_dofs)
    joints=[m.joint(j) for j in range(m.njnt) if m.jnt_limited[j] and m.jnt_dofadr[j] in dofs]
    jac=np.zeros((len(ids),3,m.nv))
    jr=np.zeros((2,3,m.nv))
    jc=np.zeros((3,m.nv))
    jp=np.zeros((3,m.nv))
    result=np.empty((len(states),m.nv))
    for i,(pose,goal) in enumerate(zip(states,target,strict=True)):
        d.qpos[:]=pose
        mj.mj_fwdPosition(m,d)
        foot=d.xpos[feet].copy()
        height=foot[:,2]-foot[:,2].min()
        # Preserve the sole transform while loaded and fade the constraint across liftoff and landing.
        stance=np.clip(1.-height/.04,0,1)
        foot[:,:2]+=placement*gain
        angles=Rotation.from_matrix(d.xmat[feet].reshape(2,3,3))
        pelvis=Rotation.from_matrix(d.xmat[ids[0]].reshape(3,3))
        pelvis_weight=.35
        if tilt_limit is not None and height[('right','left').index(support)]>.03:
            up=pelvis.as_matrix()[:,2]
            vertical=np.array([0.,0.,1.])
            angle=np.arccos(np.clip(up[2],-1,1))
            excess=angle-np.deg2rad(tilt_limit)
            if excess>0:
                axis=np.cross(up,vertical)
                pelvis=Rotation.from_rotvec(axis*excess/np.linalg.norm(axis))*pelvis
                pelvis_weight=1.5
        mass=d.subtree_com[ids[0],:2]+gain*.5*errors[i,0,:2]
        desired=d.xpos[ids]+gain*errors[i]
        for _ in range(12):
            mj.mj_kinematics(m,d)
            mj.mj_comPos(m,d)
            for j,body in enumerate(ids):
                mj.mj_jacBody(m,d,jac[j],jr[j-7] if j in (7,8) else None,body)
            mj.mj_jacSubtreeCom(m,d,jc,ids[0])
            mj.mj_jacBody(m,d,None,jp,ids[0])
            rotation=Rotation.from_matrix(d.xmat[feet].reshape(2,3,3))
            orientation=Rotation.from_matrix(d.xmat[ids[0]].reshape(3,3))
            residual=desired-d.xpos[ids]
            weights=np.clip(np.linalg.norm(residual,axis=1)/.004,1,6)
            fw=stance[:,None]*np.array([8.,8.,65.])
            rw=.2+10*stance
            matrix=np.vstack(((weights[:,None,None]*jac).reshape(-1,m.nv),
                              (fw[:,:,None]*jac[[7,8]]).reshape(6,m.nv),(rw[:,None,None]*jr).reshape(6,m.nv),
                              16*jc[:2],pelvis_weight*jp))[:,dofs]
            rhs=np.r_[(weights[:,None]*residual).ravel(),(fw*(foot-d.xpos[feet])).ravel(),
                      (rw[:,None]*(angles*rotation.inv()).as_rotvec()).ravel(),
                      16*(mass-d.subtree_com[ids[0],:2]),pelvis_weight*(pelvis*orientation.inv()).as_rotvec()]
            step=np.zeros(m.nv)
            step[dofs]=np.linalg.solve(matrix.T@matrix+.016*np.eye(len(dofs)),matrix.T@rhs)
            mj.mj_integratePos(m,d.qpos,step,min(1.,.03/max(abs(step).max(),1e-10)))
            enforce_ranges(m,d.qpos,joints)
            if abs(step).max()<1e-5:
                break
        mj.mj_differentiatePos(m,result[i],1.,pose,d.qpos)
    return gaussian_filter1d(result,.75,axis=0,mode='nearest'),placement*gain


def replay(job):
    parent,gain,tilt_limit,new_source,shared_shoes,keep_endpoints=job
    trial=HERE/parent['trial']
    info=read(trial/'report.json')
    rig=Path(info['rig'])
    previous_source=Path(info['source'])
    src=previous_source if new_source is None else new_source
    support=src.parent.name.split('-')[0]
    assert support in ('left','right') and previous_source.parent.name==src.parent.name
    assert digest(rig/'actuated_model.xml')==parent['physics_sha256']
    assert digest(previous_source/'motion.npz')==parent['original_sha256']
    source_hash=digest(src/'motion.npz')
    assert digest(trial/'native-poses.npz')==parent['native_trajectory_sha256']
    assert digest(trial/'plan.npz')==parent['plan_sha256']
    m=mj.MjModel.from_xml_path(str(rig/'actuated_model.xml'))
    with np.load(src/'motion.npz') as f:
        t,target=reference(m,f['positions_y_up'],read(src/'generation.json')['fps'])
    target[:,13]=calibrated_head(m,target,info['head_calibration_chest_local'])
    target[:,:,2]+=info['installation_vertical_shift_m']
    idx=np.rint(t/m.opt.timestep).astype(int)
    with np.load(trial/'native-poses.npz') as native,np.load(trial/'trajectory.npz') as trace:
        np.testing.assert_allclose(t,native['time_s'][idx],atol=1e-9)
        states=native['qpos'][idx]
        loads=trace['load_N'][np.maximum(0,idx-1)]
    if shared_shoes:
        from dip_shared_shoes import fit
        delta,placement=fit(m,states,target,loads,gain,tilt_limit,support=support)
    else:
        delta,placement=corrections(m,states,target,loads,gain,tilt_limit,support)
    with np.load(trial/'plan.npz') as old:
        np.testing.assert_array_equal(t,old['time_s'])
        q=old['qpos']
        torque=old['torque_nm']
        pressure=old.get('desired_pressure_xy')
        initial=installed_commands(trial,old) if keep_endpoints else None
    if keep_endpoints:
        from dip_takeoff_clearance import smooth
        delta*=smooth(np.minimum(t,t[-1]-t)/.35)[:,None]
    for pose,change in zip(q,delta,strict=True):
        mj.mj_integratePos(m,pose,change,1.)
    # Match the real compliant floor response at release. Keep the source's world registration.
    if not keep_endpoints:
        q[0],initial=terminal_equilibrium(m,q[0])
    estimates=plan_forces(m,q,t,support,initial,pressure)
    tag=f'-repeat{gain:g}'+(f'-tilt{tilt_limit:g}' if tilt_limit is not None else '')
    if shared_shoes:
        tag+='-shared-shoes'
    if keep_endpoints:
        tag+='-installed'
    if new_source is None:
        out=trial.with_name(trial.name+tag)
    else:
        out=src.parents[1]/'physics'/parent['build']/src.name/('family'+tag)
    out.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(out/'plan.npz',time_s=t,qpos=q,initial_ctrl=initial,torque_nm=torque,
                        **({'desired_pressure_xy':pressure} if pressure is not None else {}),unsupported_root=estimates['unsupported_root'],
                        applied_delta=delta,**({'support_phase_xy_yaw':placement} if shared_shoes else {'foot_shift_xy':placement}))
    run(rig,src,out,True,False,False,False,False,True,motion_contacts=True,head_calibration=info['head_calibration_chest_local'],
        moving_start=(q[0],initial,info['installation_vertical_shift_m'],info['loaded_start_transition_s']),
        prepared_qpos=q,planned_torques=torque)
    check=dict(rig_sha256=parent['physics_sha256'],source_sha256=source_hash,plan_sha256=digest(out/'plan.npz'))
    (out/'check.json').write_text(json.dumps(check,indent=2)+'\n')
    return dict(build=parent['build'],fit_generated=True,native=audit(out),gain=gain,tilt_limit_deg=tilt_limit,
                previous_trial=parent['trial'],previous_native_sha256=parent['native_trajectory_sha256'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('comparison',type=Path)
    p.add_argument('--clip',required=True)
    p.add_argument('--gain',type=float,default=.6)
    p.add_argument('--tilt-limit',type=float,help='Pelvis tilt target in degrees while the swing ankle is raised')
    p.add_argument('--sources-bank',type=Path,help='Use these measured trials as the starting controls for new family-guided clips')
    p.add_argument('--shared-shoes',action='store_true',help='Fit three support phase positions and headings across the full source')
    p.add_argument('--contact-feedback',action='store_true',help='Use contact-valid parent executions as generation guides and keep the installed endpoints')
    a=p.parse_args()
    if a.tilt_limit is not None and not 0<a.tilt_limit<15:
        p.error('Tilt target must be between zero and the 15 degree action threshold')
    if not 0<a.gain<=1:
        p.error('Gain must be positive and at most one')
    if a.contact_feedback and not (a.sources_bank and a.shared_shoes):
        p.error('Contact feedback requires a screened bank and shared shoe fit')
    rows=[r['native'] for r in read(a.comparison) if Path(r['native']['source']).name==a.clip and r['fit_generated']]
    if len({r['build'] for r in rows})!=3 or len(rows)!=3:
        p.error('A single source on all three rigs is required')
    sources=[None]
    if a.sources_bank:
        folder=a.sources_bank.resolve()
        family=a.comparison.parent/('contact-feedback-'+a.clip if a.contact_feedback else 'family-feedback')
        lineage=read(family/'lineage.json')
        assert read(folder/'request.json')['family_reference_sha256']==digest(family/'goals.npz')==lineage['goals_sha256']
        excluded=set(lineage.get('excluded_builds',[]))
        assert set(r['native_trajectory_sha256'] for r in rows if r['build'] not in excluded)==set(r['native_sha256'] for r in lineage['parents'])
        if a.contact_feedback:
            assert digest(a.comparison)==lineage['comparison_sha256']
        hashes={str(folder/r['clip']):r['sha256'] for r in read(folder/'model-replay.json')['rows']}
        sources=[HERE/k for k in read(folder/'screen.json')['candidates']]
        assert all(digest(src/'motion.npz')==hashes[str(src)] for src in sources)
    jobs=[(r,a.gain,a.tilt_limit,src,a.shared_shoes,a.contact_feedback) for src in sources for r in rows]
    results=[]
    if jobs:
        with ProcessPoolExecutor(max_workers=min(6,len(jobs))) as pool:
            results=list(pool.map(replay,jobs))
    suffix=f'-{a.clip}-repeat{a.gain:g}'
    if a.tilt_limit is not None:
        suffix+=f'-tilt{a.tilt_limit:g}'
    if a.shared_shoes:
        suffix+='-shared-shoes'
    if a.contact_feedback:
        suffix+='-installed'
    dest=a.comparison.with_stem(a.comparison.stem+suffix)
    if a.sources_bank:
        dest=folder/'physics'/('family'+suffix+'.json')
        dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(results,indent=2)+'\n')
    print([(r['build'],r['native']['max_source_error_cm'],r['native']['original_pass']) for r in results])
