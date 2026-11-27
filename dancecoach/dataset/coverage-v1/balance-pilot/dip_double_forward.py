"""Repeat a qualified motor plan twice on one continuous MuJoCo clock."""
import argparse
import mujoco as mj
import json
from pathlib import Path
import sys
import numpy as np
from omni_alignment import run
from equilibrium_stance import installed_commands
from omni_replay_guides import digest

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('bank',type=Path)
parser.add_argument('--transition',action='store_true')
parser.add_argument('--settle',action='store_true',help='Hold the installed standing reference for one second after the transition')
parser.add_argument('--repeat-ramp',action='store_true',help='Blend from the installed torque again at the second lift')
parser.add_argument('--audit-shoe',action='store_true',help='Repeat the large-rig trial with a right shoe force observer')
parser.add_argument('--foot-feedback',action='store_true',help='Test right foot orientation feedback during the second lowering')
parser.add_argument('--early-foot-feedback',action='store_true',help='Apply the loaded right-foot correction from the transition on all three rigs')
parser.add_argument('--blend-support',action='store_true',help='End the bridge at the installed standing torque')
parser.add_argument('--correct-poses',action='store_true',help='Fit residuals from the previous powered run at source key times')
parser.add_argument('--constrain-shoes',action='store_true',help='Restrict pose corrections to the null space of the loaded ankle Jacobians')
parser.add_argument('--landing-test',action='store_true',help='Test the measured first-landing placement correction on the large rig')
parser.add_argument('--landing-mm',type=float,default=5.5,help='Forward-axis landing compensation in millimeters')
parser.add_argument('--landing-x-mm',type=float,default=0.,help='Lateral landing compensation in millimeters')
parser.add_argument('--landing-lift-mm',type=float,default=0.,help='Peak additional pre-touchdown clearance around 7.32 seconds')
args=parser.parse_args()
if args.landing_test and not args.constrain_shoes:
    parser.error('--landing-test requires --constrain-shoes')
if args.constrain_shoes and not args.correct_poses:
    parser.error('--constrain-shoes requires --correct-poses')
if args.correct_poses and not args.blend_support:
    parser.error('--correct-poses requires --blend-support')
if args.blend_support and not args.early_foot_feedback:
    parser.error('--blend-support requires --early-foot-feedback')
if args.early_foot_feedback and not args.foot_feedback:
    parser.error('--early-foot-feedback requires --foot-feedback')
if args.foot_feedback and (not args.repeat_ramp or args.audit_shoe):
    parser.error('--foot-feedback requires --repeat-ramp and its own trial')
if args.audit_shoe and not args.repeat_ramp:
    parser.error('--audit-shoe requires --repeat-ramp')
if args.repeat_ramp and not args.settle:
    parser.error('--repeat-ramp requires --settle')
if args.settle and not args.transition:
    parser.error('--settle requires --transition')
hold_frames=20 if args.settle else 0
bank=args.bank.resolve()
duration=2 if args.transition else 0
u=np.arange(1,20*duration+1)/(20*duration+1)
blend=u**3*(10-15*u+6*u**2)

def join(values):
    bridge=values[-1]+blend.reshape((-1,)+(1,)*(values.ndim-1))*(values[0]-values[-1])
    return np.concatenate((values,bridge,np.repeat(values[:1],hold_frames,axis=0),values))

out=bank/('double-forward-transition' if duration else 'double-forward')
if args.settle:
    out=bank/'double-forward-transition-settle'
if args.repeat_ramp:
    out=bank/'double-forward-repeat-ramp'
if args.audit_shoe:
    out=bank/'double-forward-shoe-audit'
if args.foot_feedback:
    out=bank/'double-forward-foot-feedback'
if args.early_foot_feedback:
    out=bank/'double-forward-early-foot-feedback'
if args.blend_support:
    out=bank/'double-forward-support-blend'
if args.correct_poses:
    out=bank/'double-forward-correct-poses'
if args.constrain_shoes:
    out=bank/'double-forward-constrained-poses'
if args.landing_test:
    out=bank/('double-forward-landing-test' if args.landing_mm==5.5 else f'double-forward-landing-{args.landing_mm:g}mm')
if args.landing_test and args.landing_x_mm:
    out=bank/f'double-forward-landing-y{args.landing_mm:g}-x{args.landing_x_mm:g}mm'
if args.landing_test and args.landing_lift_mm:
    out=out.with_name(out.name+f'-lift{args.landing_lift_mm:g}mm')
source=out/'source'
source.mkdir(parents=True,exist_ok=True)
rows=[]
for size in (('large',) if args.landing_test or args.audit_shoe or (args.foot_feedback and not args.early_foot_feedback) else ('small','baseline','large')):
    capture=bank/'development-captures/261140086-0'/('mri-'+size)
    info=json.loads((capture/'controller-report.json').read_text())
    trial=Path(__file__).resolve().parent/json.loads((capture/'motion-check.json').read_text())['controller_trial']
    rig=Path(info['rig'])
    original=Path(info['source'])
    if not rows:
        with np.load(original/'motion.npz') as z:
            np.savez_compressed(source/'motion.npz',positions_y_up=join(z['positions_y_up']))
        (source/'generation.json').write_text(json.dumps(dict(fps=20,method='Two repetitions of the same generated clip',transition_s=duration,settle_s=hold_frames/20,parent_sha256=digest(original/'motion.npz'))))
    dest=out/size
    with np.load(trial/'plan.npz') as plan:
        q=join(plan['qpos'])
        if duration:
            model=mj.MjModel.from_xml_path(str(rig/'actuated_model.xml'))
            delta=np.empty(model.nv)
            mj.mj_differentiatePos(model,delta,1.,plan['qpos'][-1],plan['qpos'][0])
            for pose,weight in zip(q[len(plan['qpos']):],blend):
                pose[:]=plan['qpos'][-1]
                mj.mj_integratePos(model,pose,delta,weight)
        motors=join(plan['torque_nm'])
        if args.settle:
            start=len(plan['qpos'])+len(blend)
            support_effort=installed_commands(trial,plan)
            motors[start:start+hold_frames]=support_effort
            if args.blend_support:
                previous=plan['torque_nm'][-1]
                motors[len(plan['qpos']):start]=previous+blend[:,None]*(support_effort-previous)
        if args.correct_poses:
            from world_reference import BODIES
            from scipy.ndimage import gaussian_filter1d
            prior=bank/'double-forward-support-blend'/size
            data=mj.MjData(model)
            ids=[model.body('body_'+name).id for name in BODIES]
            jac=np.empty((len(ids),3,model.nv))
            updates=np.zeros((len(q),model.nv))
            with np.load(prior/'trajectory.npz') as old:
                loads=old['load_N'] if args.constrain_shoes else None
                times=old['time_s']
                residual=old['generated']-old['actual']
                for i in range(200,len(q)):
                    when=i/20
                    # Interpolate the measured residual on the 50 Hz clock.
                    before=int(when*50)
                    frac=when*50-before
                    err=(1-frac)*residual[before]+frac*residual[before+1]
                    data.qpos[:]=q[i]
                    mj.mj_fwdPosition(model,data)
                    for j,body in enumerate(ids):
                        mj.mj_jacBody(model,data,jac[j],None,body)
                    weights=np.clip((np.linalg.norm(err,axis=1)-.005)/.004,0,2)
                    matrix=jac.reshape(-1,model.nv)
                    rhs=(weights[:,None]*err*.55).ravel()
                    basis=np.eye(model.nv)
                    if args.constrain_shoes:
                        from scipy.linalg import null_space
                        constraints=[]
                        for side in range(2):
                            if loads[round(when/model.opt.timestep)-1,side]>10:
                                linear=np.empty((3,model.nv))
                                angular=np.empty_like(linear)
                                mj.mj_jacBody(model,data,linear,angular,ids[7+side])
                                constraints.extend((linear,angular))
                        if constraints:
                            basis=null_space(np.vstack(constraints))
                    reduced=matrix@basis
                    updates[i]=basis@np.linalg.solve(reduced.T@reduced+.04*np.eye(basis.shape[1]),reduced.T@rhs)
            updates=gaussian_filter1d(updates,1.,axis=0,mode='nearest')
            for i in range(200,len(q)):
                mj.mj_integratePos(model,q[i],updates[i],min(1.,(i-200)/5))
        if args.landing_test:
            # Ramp the landing correction in flight, hold across touchdown, then release.
            for i in range(136,171):
                t=i/20
                gain=np.clip(min((t-6.8)/.5,(8.5-t)/.7),0,1)
                data.qpos[:]=q[i]
                mj.mj_fwdPosition(model,data)
                linear=np.empty((3,model.nv))
                angular=np.empty_like(linear)
                mj.mj_jacBody(model,data,linear,angular,ids[BODIES.index('left_ankle')])
                jacobian=np.vstack((linear,angular))[:,6:]
                step=np.zeros(model.nv)
                clearance=args.landing_lift_mm*.001*np.exp(-.5*((t-7.32)/.10)**2)
                offset=[args.landing_x_mm*.001*gain,-args.landing_mm*.001*gain,clearance,0,0,0]
                step[6:]=np.linalg.lstsq(jacobian,offset,rcond=1e-4)[0]
                mj.mj_integratePos(model,q[i],step,1.)
        observer=None
        if args.audit_shoe:
            right_sections={model.geom(f'sole_right_section_{idx:02}').id:idx for idx in range(6)}
            section_load=np.zeros((46000,6))
            wrench=np.zeros(6)
            def observer(model,data,step):
                for index,contact in enumerate(data.contact):
                    a,b=map(int,contact.geom)
                    for shoe,other in ((a,b),(b,a)):
                        if shoe in right_sections and model.geom_type[other]==mj.mjtGeom.mjGEOM_PLANE:
                            mj.mj_contactForce(model,data,index,wrench)
                            section_load[step,right_sections[shoe]]+=wrench[0]
        run(rig,source,dest,True,False,False,False,False,True,motion_contacts=True,step_observer=observer,right_foot_feedback_s=(10. if args.early_foot_feedback else 19.2) if args.foot_feedback else None,restart_ramp_s=13. if args.repeat_ramp else None,
            head_calibration=info['head_calibration_chest_local'],prepared_qpos=q,planned_torques=motors,
            moving_start=(q[0],installed_commands(trial,plan),info['installation_vertical_shift_m'],info['loaded_start_transition_s']))
    with np.load(dest/'trajectory.npz') as z:
        if args.audit_shoe:
            prior=bank/'double-forward-repeat-ramp'/size
            with np.load(prior/'native-poses.npz') as previous,np.load(dest/'native-poses.npz') as current:
                np.testing.assert_array_equal(previous['qpos'],current['qpos'])
            np.testing.assert_allclose(section_load.sum(axis=1),z['load_N'][:,1],atol=1e-9,rtol=0)
            np.savez_compressed(dest/'right-section-load.npz',load_N=section_load,dt_s=.0005)
            summary={str(end):section_load[end*2000-400:end*2000].mean(axis=0).tolist() for end in (10,23)}
            (dest/'right-section-mean-N.json').write_text(json.dumps(summary,indent=2)+'\n')
        t=z['time_s']; h=z['actual'][:,z['landmarks'].tolist().index('left_ankle'),2]
        rise=h-h[0]; holds=[float(np.median(rise[(t>=start)&(t<=start+3.2)])*1000) for start in (3.2,13.2+duration+hold_frames/20)]
        middle=float(np.max(abs(rise[(t>=9)&(t<=10)]))*1000)
        peak=float(np.linalg.norm(z['actual']-z['generated'],axis=2).max()*1000)
    report=json.loads((dest/'report.json').read_text())
    rows.append(dict(size=size,hold_rises_mm=holds,between_max_offset_mm=middle,peak_50hz_error_mm=peak,
                     sole_only_steps=report['sole_only_steps'],parent_plan_sha256=digest(trial/'plan.npz'),native_sha256=digest(dest/'native-poses.npz')))
(out/'results.json').write_text(json.dumps(rows,indent=2)+'\n')
