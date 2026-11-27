"""Small algebra boundary for a contact-aware bounded inverse-dynamics policy.

Forces are proposal variables, NEVER injected into MuJoCo. All six unactuated
root equations are enforced by eliminating acceleration with the mass matrix.
The optimizer has only box bounds: normalized motor torques and nonnegative
weights on a conservative friction pyramid at ACTUAL native contact locations.
"""
from __future__ import annotations
import math
import numpy as np
from bounded_lsq import solve_box_lsq, NumericalFailure

PROFILE = {
    'schema':'dancemotion.contact_aware_acceleration_policy.v1',
    'posture_frequency_rad_s':8.0,
    'root_attitude_frequency_rad_s':6.0,
    'com_frequency_rad_s':5.0,
    'contact_velocity_gain_per_s':40.0,
    'weights':{'posture':1.0,'root_attitude':5.0,'com':50.0,'contact':200.0},
    'acceleration_scales':{'posture_rad_s2':10.0,'root_rad_s2':10.0,'com_m_s2':1.0,'contact_m_s2':1.0},
    'effort_regularization':1e-3,
    'maximum_native_contacts':96,
    'deduplication_distance_m':1e-8,
    'contact_dist_max_m':0.0,
    'normalized_ray_upper_bound':2.0,
    'normalized_kkt_tolerance':2e-6,
    'equation_residual_tolerance_N_or_Nm':2e-6,
    'contact_prediction':'instantaneous rigid-contact acceleration objective; actual MuJoCo contacts remain soft',
    'contact_force_basis':'four diagonal rays inscribed in each native circular friction cone',
    'force_availability':'current native floor-contact constraints only; no planned airborne support',
    'controller_scope':'one slow bend, not walking, protective falling or general recovery',
}


def require(ok, message):
    if not ok: raise ValueError(message)


def array(value, shape=None, name='array'):
    a=np.asarray(value,dtype=float)
    require(shape is None or a.shape==shape, 'Invalid shape: '+name)
    require(np.all(np.isfinite(a)), 'Nonfinite '+name)
    return a


def rays(normal, mu):
    """World forces with normal component one; convex cone is INSIDE Coulomb."""
    n=array(normal,(3,),'normal')
    require(abs(float(np.linalg.norm(n))-1)<1e-8,'Normal is not unit')
    require(isinstance(mu,(int,float,np.floating)) and not isinstance(mu,bool) and math.isfinite(mu) and mu>0,'Invalid friction')
    seed=np.eye(3)[int(np.argmin(np.abs(n)))]
    t=np.cross(n,seed);t/=np.linalg.norm(t);u=np.cross(n,t)
    s=float(mu)/math.sqrt(2)
    return np.stack([n+s*(a*t+b*u) for a,b in ((1,1),(1,-1),(-1,1),(-1,-1))],axis=1)


def motor_matrix(nv, bindings, free):
    require(len(set(free))==6,'Expected six free-root rows')
    used=[int(b['dof_address']) for b in bindings]
    require(len(used)==len(set(used)) and not set(used)&set(free) and set(used)|set(free)==set(range(nv)), 'Actuator coverage/root routing differs')
    lim=array([b['limit_Nm'] for b in bindings],(len(bindings),),'motor limits')
    require(np.all(lim>0),'Motor limit must be positive')
    S=np.zeros((nv,len(bindings)));S[used,range(len(bindings))]=lim
    return S,lim,used


def problem(B, bias_acc, tasks, motor_count, ray_count):
    """qdd=B*x+bias_acc. Tasks are weighted acceleration objectives, not forces."""
    B=array(B,name='acceleration map');nv,n=B.shape
    bias_acc=array(bias_acc,(nv,),'free acceleration')
    require(n==motor_count+ray_count and motor_count>0 and ray_count>=0,'Variable coverage differs')
    blocks=[];rhs=[];descriptors=[]
    for name,J,a,weight,scale in tasks:
        J=array(J,name=name+' Jacobian');a=array(a,(J.shape[0],),name+' acceleration')
        require(J.shape[1]==nv and weight>0 and scale>0,'Invalid task')
        factor=math.sqrt(weight)/scale
        blocks.append(factor*(J@B));rhs.append(factor*(a-J@bias_acc))
        descriptors.append((name,J,a))
    A=np.vstack(blocks);y=np.concatenate(rhs)
    H=A.T@A+PROFILE['effort_regularization']*np.eye(n);g=-A.T@y
    # Diagonal preconditioning only changes solver coordinates, not the problem.
    scale=1/np.sqrt(np.diag(H))
    lower=np.r_[-np.ones(motor_count),np.zeros(ray_count)]
    upper=np.r_[np.ones(motor_count),np.full(ray_count,PROFILE['normalized_ray_upper_bound'])]
    return {'H':H,'g':g,'solver_H':np.ascontiguousarray(H*scale[:,None]*scale[None,:]),
            'solver_g':np.ascontiguousarray(g*scale),'scale':scale,'lower':lower,'upper':upper,
            'solver_lower':np.ascontiguousarray(lower/scale),'solver_upper':np.ascontiguousarray(upper/scale),
            'B':B,'bias_acc':bias_acc,'tasks':descriptors,'A':A,'y':y}


def check_solution(p,z):
    z=array(z,(len(p['g']),),'optimizer result')
    lo,hi=p['solver_lower'],p['solver_upper']
    require(np.all(z>=lo-1e-8) and np.all(z<=hi+1e-8),'Optimizer violated a box bound')
    grad=p['solver_H']@z+p['solver_g']
    # Coordinate-wise KKT signs; no clipping/repair of the solver result.
    residual=grad.copy();tol=1e-7
    residual[(z<=lo+tol)&(grad>=0)]=0
    residual[(z>=hi-tol)&(grad<=0)]=0
    relative=float(np.max(np.abs(residual))/(1+np.max(np.abs(p['solver_g']))))
    require(relative<=PROFILE['normalized_kkt_tolerance'],'Optimizer KKT residual exceeds declared tolerance')
    x=p['scale']*z
    require(np.all(x>=p['lower']-1e-9) and np.all(x<=p['upper']+1e-9),'Unscaled command violates bounds')
    a=p['B']@x+p['bias_acc']
    errors={name:float(np.linalg.norm(J@a-wanted)) for name,J,wanted in p['tasks']}
    return x,a,{'normalized_kkt_residual':relative,'task_acceleration_error_norms':errors,
                'objective':float(.5*x@p['H']@x+p['g']@x)}


SOLVER = {
    'schema':'dancemotion.square_root_bounded_solver.v1',
    'method':'feasible_active_set_with_SVD_free_subproblems',
    'objective':'0.5*||A*x-y||^2 + 0.5*0.001*||x||^2, original box bounds',
    'factored_kkt_target':2e-8,
    'final_audit':'unchanged check_solution, normalized tolerance 2e-6',
    'free_solve_budget':'8*n+32',
    'new_dependencies':[],
    'fallback_solver':False,
    'physical_profile_changed':False,
}


def solve_bounded(p):
    """Solve the original task residuals without forming normal equations to solve.

    H/g remain in p solely for the existing, independent post-solve audit.
    The 0.001 effort term is an explicit block in the square-root system;
    it is neither increased nor discarded. There is one numerical path.
    """
    try:
        n=len(p['g'])
        A=array(p['A'],name='weighted residual matrix')
        require(A.ndim==2 and A.shape[1]==n,'Residual column count differs')
        y=array(p['y'],(A.shape[0],),'weighted target')
        C=np.vstack((A,np.sqrt(PROFILE['effort_regularization'])*np.eye(n)))
        d=np.concatenate((y,np.zeros(n)))
        x,numerical=solve_box_lsq(C,d,p['lower'],p['upper'],p['scale'],
                                1+float(np.max(np.abs(p['solver_g']))),
                                tolerance=SOLVER['factored_kkt_target'])
        # Mandatory existing audit in the original solver coordinates.
        # No tolerance change, solution clipping or physical-state mutation.
        z=x/p['scale']
        x,acc,audit=check_solution(p,z)
        audit.update(numerical)
        return x,acc,audit
    except (ValueError,np.linalg.LinAlgError) as exc:
        arrays={k:np.array(v,copy=True) for k,v in p.items()
                if isinstance(v,np.ndarray) and v.dtype.kind in 'fiu'}
        if 'x' in locals():arrays['last_proposal_x']=np.array(x,copy=True)
        details=getattr(exc,'details',{})
        raise NumericalFailure(str(exc),arrays=arrays,details=details) from exc


def actuator_commands(tau, velocity, bindings):
    """Translate desired NET torque into the unchanged affine actuator input.

    Native motor law is clamp(ctrl-kd*velocity). Compensation is an explicit
    motor-interface conversion, not an extra whole-body feedback term. The
    original implicit damping remains in the engine between sampled commands.
    """
    tau=array(tau,(len(bindings),),'net motor torque');velocity=array(velocity,name='velocity')
    require(all(abs(tau[i])<=b['limit_Nm']+1e-7 for i,b in enumerate(bindings)),'Net torque outside original motor limits')
    return np.asarray([tau[i]+b['kd_Nm_s_per_rad']*velocity[b['dof_address']] for i,b in enumerate(bindings)])


def add_feedback(position_error,velocity_error,acceleration,omega):
    e=array(position_error);v=array(velocity_error,e.shape);a=array(acceleration,e.shape)
    require(math.isfinite(omega) and omega>0,'Invalid feedback frequency')
    return a+omega*omega*e+2*omega*v
