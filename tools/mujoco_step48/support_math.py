"""A sufficient four-point support witness, not a general feasibility optimizer.

No simulation or state mutation. Forces are allocated on a coplanar rectangular
subset of the existing soles. Failure of this one allocation does NOT prove that
another contact-force distribution is impossible. No force/torque is clipped to
manufacture a witness.
"""
from __future__ import annotations
import math

POINT_NAMES=('left_heel','left_forefoot','right_heel','right_forefoot')
WRENCH_TOL=1e-6
TORQUE_TOL=1e-7
POINT_TOL=1e-8


def require(ok, message):
    if not ok: raise ValueError(message)


def finite(x):
    return isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x)


def vector(x,n=3):
    require(isinstance(x,(list,tuple)) and len(x)==n and all(finite(y) for y in x),'Invalid finite vector')
    return [float(y) for y in x]


def cross(a,b):
    return [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]


def wrench(points, forces, origin):
    origin=vector(origin)
    require(set(points)==set(forces),'Point/force coverage differs')
    total=[0.,0.,0.];moment=[0.,0.,0.]
    for name in points:
        p,f=vector(points[name]),vector(forces[name])
        m=cross([a-b for a,b in zip(p,origin)],f)
        for k in range(3): total[k]+=f[k];moment[k]+=m[k]
    return total,moment


def allocate(points,force,moment,origin,mu):
    """Proportional shear and bilinear normal loads at four rectangular points.

    Normal loads reproduce vertical force and roll/pitch moment. Shear follows
    the same weights. A residual yaw moment is measured, never silently dropped.
    Negative normal weights, excessive friction, or torsion make this allocation
    unsuccessful. They are not corrected, clipped, or hidden.
    """
    require(set(points)==set(POINT_NAMES),'Expected exactly four declared sole points')
    points={k:vector(points[k]) for k in POINT_NAMES}
    f,m,o=vector(force),vector(moment),vector(origin)
    require(finite(mu) and mu>0,'Invalid friction coefficient')
    lh,lf,rh,rf=(points[k] for k in POINT_NAMES)
    xl,xr,yh,yf,z=lh[0],rh[0],lh[1],lf[1],lh[2]
    require(xr-xl>1e-8 and yf-yh>1e-8,'Degenerate or reversed support rectangle')
    expected=((xl,yh,z),(xl,yf,z),(xr,yh,z),(xr,yf,z))
    require(max(math.dist(p,e) for p,e in zip(points.values(),expected))<=POINT_TOL,'Support points are not the declared planar rectangle')
    if f[2]<=1e-9:
        return {'status':'NO_WITNESS_WITH_DECLARED_ALLOCATION','passed':False,
                'failed_checks':['positive_required_vertical_force'],'force_world_N':f,
                'moment_about_root_world_Nm':m,'cop_world_m':None,'forces_N':None,
                'checks':{'positive_required_vertical_force':False}}
    cop=[o[0]+((z-o[2])*f[0]-m[1])/f[2],
         o[1]+(m[0]+(z-o[2])*f[1])/f[2],z]
    wx=(cop[0]-xl)/(xr-xl);wy=(cop[1]-yh)/(yf-yh)
    weights=((1-wx)*(1-wy),(1-wx)*wy,wx*(1-wy),wx*wy)
    forces={n:[w*x for x in f] for n,w in zip(POINT_NAMES,weights)}
    gotf,gotm=wrench(points,forces,o)
    fr=math.dist(f,gotf);mr=math.dist(m,gotm)
    checks={'positive_required_vertical_force':True,
            'cop_inside_declared_rectangle':xl-POINT_TOL<=cop[0]<=xr+POINT_TOL and yh-POINT_TOL<=cop[1]<=yf+POINT_TOL,
            'nonnegative_normal_loads':all(v[2]>=-WRENCH_TOL for v in forces.values()),
            'coulomb_friction':all(math.hypot(v[0],v[1])<=mu*max(0.,v[2])+WRENCH_TOL for v in forces.values()),
            'full_force_balance':fr<=WRENCH_TOL,'full_moment_balance':mr<=WRENCH_TOL}
    passed=all(checks.values())
    return {'status':'RIGID_SUPPORT_WITNESS_FOUND' if passed else 'NO_WITNESS_WITH_DECLARED_ALLOCATION',
            'passed':passed,'checks':checks,'failed_checks':[k for k,v in checks.items() if not v],
            'force_world_N':f,'moment_about_root_world_Nm':m,'cop_world_m':cop,
            'forces_N':forces,'point_weights':dict(zip(POINT_NAMES,weights)),
            'force_residual_N':fr,'moment_residual_Nm':mr,
            'minimum_rectangle_margin_m':min(cop[0]-xl,xr-cop[0],cop[1]-yh,yf-cop[1])}


def generalized_contact(jacobians,forces,nv):
    require(set(jacobians)==set(forces),'Jacobian/force coverage differs')
    out=[0.]*nv
    for n in jacobians:
        j=jacobians[n];f=vector(forces[n])
        require(len(j)==3 and all(len(row)==nv and all(finite(x) for x in row) for row in j),'Malformed contact Jacobian')
        for c in range(nv):out[c]+=sum(j[r][c]*f[r] for r in range(3))
    return out


def torque_accounting(demand,ground,bias,velocity,bindings,free_dofs):
    """M*a + bias - passive = motor + J^T*f, including the free-root rows."""
    n=len(demand)
    for x in (demand,ground,bias,velocity): vector(x,n)
    require(len(set(free_dofs))==6 and all(type(i) is int and 0<=i<n for i in free_dofs),'Invalid free-root indices')
    selected=[b['dof_address'] for b in bindings]
    require(len(set(selected))==len(selected) and set(selected).isdisjoint(free_dofs) and set(selected)|set(free_dofs)==set(range(n)), 'Actuation does not partition internal/free DOFs')
    residual=[a-b for a,b in zip(demand,ground)]
    root_error=max(abs(residual[i]) for i in free_dofs)
    rows=[];worst_ratio=0.;max_delta=0.;worst=None
    for ch in bindings:
        i=ch['dof_address'];lim=ch['limit_Nm'];kd=ch['kd_Nm_s_per_rad'];kp=ch['kp_Nm_per_rad']
        require(all(finite(v) and v>0 for v in (lim,kd,kp)),'Invalid motor parameter')
        original_raw=bias[i]-kd*velocity[i]
        original=max(-lim,min(lim,original_raw))
        required=residual[i];delta=required-original
        ratio=abs(required)/lim
        if ratio>worst_ratio:worst_ratio=ratio;worst=ch['name']
        max_delta=max(max_delta,abs(delta))
        rows.append({'actuator':ch['name'],'joint':ch['joint'],'axis':ch['axis'],
                     'required_motor_torque_Nm':required,'existing_zero_error_motor_torque_Nm':original,
                     'difference_Nm':delta,'limit_Nm':lim,'within_limit':abs(required)<=lim+TORQUE_TOL,
                     'additional_servo_error_equivalent_deg':math.degrees(delta/kp)})
    good=root_error<=WRENCH_TOL and all(x['within_limit'] for x in rows)
    return {'passed':good,'root_residual_max_N_or_Nm':root_error,
            'all_internal_torques_within_existing_bounds':all(x['within_limit'] for x in rows),
            'maximum_torque_limit_fraction':worst_ratio,'worst_limit_channel':worst,
            'maximum_existing_feedforward_difference_Nm':max_delta,'channels':rows,
            'equivalent_error_meaning':'Algebraic difference/Kp at this supplied pose/velocity; not a predicted stable equilibrium or a gain recommendation.'}
