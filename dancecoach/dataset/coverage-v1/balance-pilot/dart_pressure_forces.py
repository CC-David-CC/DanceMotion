"""Distribute inverse-dynamics forces over the native shoe contacts for each planned pose."""
import mujoco as mj
import numpy as np
from scipy.optimize import minimize



def distribute(points, preload, wrench, root):
    """Match the force and moment at the root using nonnegative floor pressures."""
    force, moment = wrench[:3], wrench[3:]
    if force[2] <= 0 or len(points) < 3:
        return None
    # Each reaction acts at the floor. Normalized loads encode the pressure center.
    center = root[:2] + (np.array([-moment[1],moment[0]])-root[2]*force[:2])/force[2]
    xy = points[:,:2]-center
    matrix = np.vstack([np.ones(len(points)),xy.T])
    if np.linalg.matrix_rank(matrix)<3:
        return None
    target = np.array([1.,0.,0.])
    prior = np.maximum(preload,0.01)
    prior /= prior.sum()
    weight = prior + 0.1/len(prior)
    weighted = weight[:,None]*matrix.T
    share = prior + weighted@np.linalg.solve(matrix@weighted,target-matrix@prior)
    if share.min() < -1e-8:
        fit = minimize(lambda x: np.sum((x-prior)**2/weight),prior,
                       jac=lambda x: 2*(x-prior)/weight,method='SLSQP',
                       bounds=[(0,1)]*len(prior),
                       constraints=[dict(type='eq',fun=lambda x:matrix@x-target,jac=lambda x:matrix)],
                       options=dict(ftol=1e-10,maxiter=40))
        if not fit.success:
            return None
        share = fit.x
    share=np.maximum(share,0)
    f=share[:,None]*force
    lever=points-root
    yaw=moment[2]-np.cross(lever,f).sum(axis=0)[2]
    inertia=share@(xy**2).sum(axis=1)
    if inertia<1e-12:
        return None
    f[:,:2]+=(share*yaw/inertia)[:,None]*np.column_stack([-xy[:,1],xy[:,0]])
    if np.any(np.abs(f[:,:2]).sum(axis=1)>.7*f[:,2]+1e-6):
        return None
    return f


def plan(model,keys,baseline):
    data=mj.MjData(model)
    floor=model.geom('floor').id
    soles={i for i in range(model.ngeom) if model.geom(i).name.startswith('sole_')}
    efforts=baseline['torque_nm'].copy()
    normals=baseline['normal_N'].copy()
    residual=baseline['unsupported_root'].copy()
    used=np.zeros(len(keys),bool)
    for i,pose in enumerate(keys):
        data.qpos[:]=pose
        data.qvel[:]=baseline['velocity'][i]
        data.qacc[:]=baseline['acceleration'][i]
        mj.mj_inverse(model,data)
        required=np.empty(model.nv)
        mj.mj_rne(model,data,1,required)
        required-=data.qfrc_passive
        # The free joint's linear generalized forces are world-aligned and
        # its three angular generalized forces live in the pelvis frame.
        pelvis=model.body('body_pelvis').id
        wrench=np.r_[required[:3],data.xmat[pelvis].reshape(3,3)@required[3:6]]
        points,loads,bodies,sides=[],[],[],[]
        for j,c in enumerate(data.contact):
            if floor not in c.geom:
                continue
            g=int(c.geom[1] if c.geom[0]==floor else c.geom[0])
            if g not in soles:
                continue
            reaction=np.empty(6)
            mj.mj_contactForce(model,data,j,reaction)
            point=c.pos.copy()
            point[2]=0.
            points.append(point)
            loads.append(reaction[0])
            bodies.append(model.geom_bodyid[g])
            sides.append(int(model.geom(g).name.startswith('sole_right')))
        if len(points)<3:
            continue
        ground=distribute(np.asarray(points),np.asarray(loads),wrench,data.xpos[pelvis])
        if ground is None:
            continue
        reaction=np.zeros(model.nv)
        jac=np.empty((3,model.nv))
        for point,body,f in zip(points,bodies,ground,strict=True):
            mj.mj_jac(model,data,jac,None,point,body)
            reaction+=f@jac
        net=required-reaction
        moment=np.zeros((model.nu,model.nv))
        mj.mju_sparse2dense(moment,data.actuator_moment,data.moment_rownnz,data.moment_rowadr,data.moment_colind)
        motor=np.linalg.lstsq(moment.T,net,rcond=None)[0]
        if np.any(abs(motor)>model.actuator_forcerange[:,1]) or np.max(abs(net-motor@moment))>1e-5:
            continue
        efforts[i]=motor
        normals[i]=np.bincount(sides,weights=ground[:,2],minlength=2)
        residual[i]=net[:6]
        used[i]=True
    status=baseline['solver_status'].copy()
    status[used]=0
    return dict(baseline,torque_nm=efforts,normal_N=normals,unsupported_root=residual,
                native_pressure_used=used,solver_status=status,fallback_solver_status=baseline['solver_status'])
