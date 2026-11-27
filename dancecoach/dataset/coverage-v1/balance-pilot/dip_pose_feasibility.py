"""Find best reached static fits to the most discrepant native state of a balance replay."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from dip_guided_balance import read
from omni_support_wrench import sole_vertices
from pose_admission import first_pose_violation
from omni_alignment import HERE
from omni_replay_guides import digest
from world_reference import BODIES, calibrated_head, reference, sample


def fits(row):
    n=row['native']
    p=HERE/n['trial']
    info=read(p/'report.json')
    xml=Path(info['rig'])/'actuated_model.xml'
    src=Path(info['source'])
    assert digest(xml)==n['physics_sha256'] and digest(src/'motion.npz')==n['original_sha256']
    assert digest(p/'native-poses.npz')==n['native_trajectory_sha256']
    m=mj.MjModel.from_xml_path(str(xml))
    d=mj.MjData(m)
    ids=[m.body('body_'+b).id for b in BODIES]
    with np.load(src/'motion.npz') as raw:
        times,goals=reference(m,raw['positions_y_up'],read(src/'generation.json')['fps'])
    goals[:,13]=calibrated_head(m,goals,info['head_calibration_chest_local'])
    goals[:,:,2]+=info['installation_vertical_shift_m']
    with np.load(p/'native-poses.npz') as states,np.load(p/'trajectory.npz') as trace:
        t,q=states['time_s'],states['qpos']
        loads=trace['load_N']
    target=sample(times,goals,t)
    err=[]
    for pose,goal in zip(q,target,strict=True):
        d.qpos[:]=pose
        mj.mj_kinematics(m,d)
        err.append(np.linalg.norm(d.xpos[ids]-goal,axis=1))
    k,j=np.unravel_index(np.argmax(err),(len(t),len(ids)))
    np.testing.assert_allclose(err[k][j]*100,n['max_source_error_cm'],atol=1e-7)
    d.qpos[:]=q[k]
    mj.mj_fwdPosition(m,d)
    loaded=np.flatnonzero(loads[max(0,k-1),:2]>1)
    ankles=np.array(ids[7:9])[loaded]
    saved_pos=d.xpos[ankles].copy()
    saved_rot=Rotation.from_matrix(d.xmat[ankles].reshape(-1,3,3))
    hinges=[m.joint(i) for i in range(m.njnt) if m.jnt_limited[i] and m.jnt_type[i]==mj.mjtJoint.mjJNT_HINGE]
    balls=[m.joint(i) for i in range(m.njnt) if m.jnt_limited[i] and m.jnt_type[i]==mj.mjtJoint.mjJNT_BALL]
    hidx=np.array([joint.qposadr[0] for joint in hinges])
    lo,hi=np.array([joint.range for joint in hinges]).T
    def pose(x):
        d.qpos[:]=q[k]
        mj.mj_integratePos(m,d.qpos,x[:-1],1.)
        mj.mj_kinematics(m,d)
    result=[]
    floor=m.geom('floor').id
    meshes={**sole_vertices(m,'left'),**sole_vertices(m,'right')}
    vertices=np.concatenate(list(meshes.values()))
    geoms=np.repeat(list(meshes),[len(v) for v in meshes.values()])
    starts=np.r_[0,np.cumsum([len(v) for v in meshes.values()])[:-1]]
    for mode in ('free','sole-plane','fixed-shoe'):
        def constraint(x):
            pose(x)
            diff=(d.xpos[ids]-target[k])*1000
            radius=x[-1]
            angles=[Rotation.from_quat(d.qpos[g.qposadr[0]:g.qposadr[0]+4],scalar_first=True).magnitude() for g in balls]
            values=[radius-np.linalg.norm(diff,axis=1),100*(d.qpos[hidx]-lo),100*(hi-d.qpos[hidx]),
                    100*(np.array([g.range[1] for g in balls])-angles)]
            if mode!='free':
                shift=(d.xpos[ankles]-saved_pos)*1000
                # Constrain footprint height and the sole normal; permit planar placement and yaw in sole-plane.
                ori=Rotation.from_matrix(d.xmat[ankles].reshape(-1,3,3))
                normal=(ori.as_matrix()[:,:,2]-saved_rot.as_matrix()[:,:,2])*1000
                sole_rot=(ori*saved_rot.inv()).as_rotvec()*1000
                errors=np.r_[shift[:,2],normal.ravel()] if mode=='sole-plane' else np.r_[shift.ravel(),sole_rot.ravel()]
                values.extend([.05-errors,.05+errors])
                # Test every sole segment, including an unloaded shoe and independently hinged toes.
                z=np.einsum('ij,ij->i',vertices,d.geom_xmat[geoms,6:])+d.geom_xpos[geoms,2]
                values.append(1000*np.minimum.reduceat(z,starts)+.99)
            return np.concatenate(values)
        initial=np.r_[np.zeros(m.nv),err[k][j]*1000+.01]
        best_pose=None
        best_radius=np.inf
        def witness(x):
            nonlocal best_pose,best_radius
            proposal=x.copy()
            pose(proposal)
            radius=1000*np.linalg.norm(d.xpos[ids]-target[k],axis=1).max()
            if radius>=best_radius:
                return
            proposal[-1]=radius+.00001
            if constraint(proposal).min() < -.0001:
                return
            if mode!='free' and first_pose_violation(m,d,[d.qpos.copy()],[t[k]]) is not None:
                return
            best_pose,best_radius=proposal,radius
        witness(initial)
        solution=minimize(lambda x:x[-1]+.002*np.dot(x[:-1],x[:-1]),initial,
                          method='SLSQP',bounds=[(-.035,.035)]*3+[(-.35,.35)]*(m.nv-3)+[(0,100)],
                          constraints=[dict(type='ineq',fun=constraint)],callback=witness,options=dict(maxiter=150,ftol=1e-8))
        witness(solution.x)
        if best_pose is None:
            raise ValueError(f'No feasible starting pose or iterate for {mode}')
        minimum=constraint(best_pose).min()
        mj.mj_fwdPosition(m,d)
        depths=[max(0.,-c.dist)*1000 for c in d.contact if floor in c.geom]
        other=[max(0.,-c.dist)*1000 for c in d.contact if floor not in c.geom]
        dist=1000*np.linalg.norm(d.xpos[ids]-target[k],axis=1)
        result.append(dict(mode=mode,solver_success=bool(solution.success),solver_status=solution.message,
                           constraints_satisfied=bool(minimum>=-1e-4),max_error_mm=float(dist.max()),worst_joint=BODIES[dist.argmax()],
                           max_floor_depth_mm=max(depths,default=0.),max_body_overlap_mm=max(other,default=0.),
                           loaded_ankle_shift_mm=(1000*(d.xpos[ankles]-saved_pos)).tolist(),qpos=d.qpos.tolist()))
    return dict(build=n['build'],source=n['source'],trial=n['trial'],native_sha256=n['native_trajectory_sha256'],
                worst_native_joint=BODIES[j],peak_time_s=float(t[k]),realized_peak_mm=1000*err[k][j],
                loaded_shoes=loaded.tolist(),fits=result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('comparison',type=Path)
    a=p.parse_args()
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(fits,read(a.comparison)))
    dest=a.comparison.with_stem(a.comparison.stem+'-floor-fit')
    dest.write_text(json.dumps(rows,indent=2)+'\n')
    for r in rows:
        print(r['build'],[(s['mode'],round(s['max_error_mm'],2),s['constraints_satisfied']) for s in r['fits']])
