"""Track a prepared transfer by measuring how the loaded rig responds to its motors."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.optimize import lsq_linear

from equilibrium_stance import ROOT
from pose_admission import first_pose_violation
from world_reference import BODIES


def replay(folder, stride, load_weight):
    prior=json.loads((folder/'report.json').read_text())
    rig=Path(prior['rig'])/'actuated_model.xml'
    m=mj.MjModel.from_xml_path(str(rig))
    d=mj.MjData(m)
    ids=[m.body('body_'+b).id for b in BODIES]
    with np.load(folder/'plan.npz') as z:
        q=z['qpos']
        time=z['time_s']
        com=z['desired_com_xy']
    with np.load(folder.parent/'loaded-equilibrium/static-fit.npz') as z:
        ctrl=z['motor_commands']
        np.testing.assert_allclose(q[0],z['qpos'],atol=1e-12,rtol=0)
    dt=m.opt.timestep
    period=time[1]-time[0]
    with np.load(folder/'trajectory.npz') as old:
        original=old['expected']
        command=old['command']
        ticks=old['time_s']
    v=np.zeros((len(q),m.nv))
    for i in range(len(q)-1):
        mj.mj_differentiatePos(m,v[i],period,q[i],q[i+1])
    # Use central velocities at keys when tracking the smooth 20 Hz reference.
    velocity=v.copy()
    velocity[1:-1]=(v[1:-1]+v[:-2])*.5
    velocity[0]=0
    ac=np.gradient(velocity,period,axis=0)
    ref=q[0].copy()
    err=np.zeros(m.nv)
    d.qpos[:]=q[0]
    d.ctrl[:]=ctrl
    mj.mj_forward(m,d)
    scale=m.actuator_forcerange[:,1]
    assert np.allclose(m.actuator_forcerange[:,0],-scale)
    assert np.allclose(m.actuator_gainprm[:,0],1.)
    floor=m.geom('floor').id
    categories=np.full(m.ngeom,2)
    for i in range(m.ngeom):
        for k,name in enumerate(['left','right']):
            if m.geom(i).name.startswith(f'sole_{name}_'):
                categories[i]=k
    wrench=np.empty(6)
    def loads():
        total=np.zeros(3)
        for j,c in enumerate(d.contact):
            if floor in c.geom:
                mj.mj_contactForce(m,d,j,wrench)
                total[categories[c.geom[1] if c.geom[0]==floor else c.geom[0]]]+=wrench[0]
        return total
    weight=m.body_mass.sum()*np.linalg.norm(m.opt.gravity)
    first_share=loads()[:2]/weight
    side=int(Path(prior['source']).parent.name.startswith('right'))
    single=np.eye(2)[side]
    delta_com=com-com[0]
    transfer=np.linalg.norm(delta_com,axis=1)
    share=first_share+(transfer/transfer.max())[:,None]*(single-first_share)
    importance=np.ones(m.nv)
    importance[:3]=9.
    importance[3:6]=3.
    kp=np.full(m.nv,110.)
    kp[:6]=145.
    kd=2*np.sqrt(kp)
    def response():
        return np.r_[importance*d.qacc,load_weight*loads()[:2]/weight]
    columns=np.empty((m.nv+2,m.nu))
    # Use current normal force, joint damping, coupled inertia and contact
    # geometry on every update. No assistance is available at the floating base.
    matrices=[np.eye(m.nu)*.12]
    zeros=np.zeros(m.nu)
    count=round(len(q)*period/dt)
    native=np.zeros((count,3))
    states=[d.qpos.copy()]
    actual=[d.xpos[ids].copy()]
    controls=[d.actuator_force.copy()]
    for step in range(count):
        if step%stride==0:
            mj.mj_forward(m,d)
            t=step*dt
            i=min(len(q)-1,int(t/period))
            j=min(i+1,len(q)-1)
            alpha=min(1.,(t-time[i])/period)
            ref[:]=q[i]
            mj.mj_integratePos(m,ref,v[i],alpha*period)
            mj.mj_differentiatePos(m,err,1.,d.qpos,ref)
            a=(1-alpha)*ac[i]+alpha*ac[j]
            vel=(1-alpha)*velocity[i]+alpha*velocity[j]
            desired=np.r_[importance*(a+kp*err+kd*(vel-d.qvel)),
                          load_weight*((1-alpha)*share[i]+alpha*share[j])]
            # Parameterize the command as a fraction of each bounded motor's force.
            bias=m.actuator_biasprm[:,2]*d.actuator_velocity
            base=np.clip((d.ctrl+bias)/scale,-1,1)
            d.ctrl[:]=base*scale-bias
            mj.mj_forwardSkip(m,d,mj.mjtStage.mjSTAGE_VEL,1)
            before=response()
            for k in range(m.nu):
                diff=.004 if base[k]<.99 else -.004
                d.ctrl[k]+=diff*scale[k]
                mj.mj_forwardSkip(m,d,mj.mjtStage.mjSTAGE_VEL,1)
                columns[:,k]=(response()-before)/diff
                d.ctrl[k]=base[k]*scale[k]-bias[k]
            matrix=np.vstack([columns,*matrices])
            delta=lsq_linear(matrix,np.r_[desired-before,zeros],bounds=(-1-base,1-base),
                             method='bvls').x
            # Force changes can open a contact. Check the actual nonlinear
            # response at the new command and backtrack when it gets worse.
            best=base
            cost=np.linalg.norm(before-desired)
            for fraction in (1.,.5,.25):
                trial=base+fraction*delta
                d.ctrl[:]=trial*scale-bias
                mj.mj_forwardSkip(m,d,mj.mjtStage.mjSTAGE_VEL,1)
                value=np.linalg.norm(response()-desired)
                if value<cost:
                    best=trial
                    break
            d.ctrl[:]=best*scale-bias
        mj.mj_step(m,d)
        native[step]=loads()
        if (step+1)%round(.02/dt)==0:
            mj.mj_forward(m,d)
            states.append(d.qpos.copy())
            actual.append(d.xpos[ids].copy())
            controls.append(d.actuator_force.copy())
    observed=np.array(actual)
    out=folder.parent/f'{folder.name}-response-{stride}-{load_weight:g}'
    out.mkdir(exist_ok=True)
    np.savez_compressed(out/'trajectory.npz',time_s=ticks,load_N=native,actual=observed,expected=original,
                        command=command,source_qpos=q,qpos=states,force_nm=controls,landmarks=BODIES)
    norm=lambda path:np.linalg.norm(observed-path,axis=2)*100
    source_error=norm(original)
    execution=norm(command)
    other=np.flatnonzero(native[:,2]>0)
    stance=(native[:,side]>0)&(native[:,1-side]==0)&(native[:,2]==0)
    edges=np.flatnonzero(np.diff(np.r_[False,stance,False])).reshape(-1,2)
    checks=dict(build=folder.parents[1].name,plan_sha256=sha256((folder/'plan.npz').read_bytes()).hexdigest(),
                rig_sha256=sha256(rig.read_bytes()).hexdigest(),update_hz=1/(dt*stride),load_weight=load_weight,
                first_nonsole_s=float(other[0]*dt) if len(other) else None,
                violation=first_pose_violation(m,mj.MjData(m),states,ticks),
                plan_violation=first_pose_violation(m,mj.MjData(m),q,time),
                max_execution_cm=float(execution.max()),max_source_cm=float(source_error.max()),
                final_source_cm=float(source_error[-1].max()),final_execution_cm=float(execution[-1].max()),
                sole_only_steps=int(((native[:,:2].sum(1)>0)&(native[:,2]==0)).sum()),steps=count,
                longest_single_s=float(np.diff(edges).max()*dt) if len(edges) else 0.,
                ended_both=bool(native[-1,:2].min()>0 and native[-1,2]==0),
                maximum_motor_fraction=float(np.max(np.abs(controls)/scale)))
    (out/'check.json').write_text(json.dumps(checks,indent=2)+'\n')
    print(checks['build'],checks['first_nonsole_s'],checks['max_execution_cm'],checks['longest_single_s'],flush=True)
    return checks


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',default='clearance-transfer')
    parser.add_argument('--build',default='mri-*')
    parser.add_argument('--stride',type=int,default=4)
    parser.add_argument('--load-weight',type=float,default=20.)
    args=parser.parse_args()
    folders=list(ROOT.glob(f'{args.build}/*/{args.plan}'))
    if not folders or args.stride<1:
        parser.error('Expected existing plans and a positive update stride')
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(partial(replay,stride=args.stride,load_weight=args.load_weight),folders))
