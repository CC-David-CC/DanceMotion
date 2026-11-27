"""Zero-step native qualification of controller algebra and actuator interface."""
from __future__ import annotations
import numpy as np
from balance_math import require,problem,solve_native,PROFILE
from balance_policy import BalancePolicy,com_kinematics,eligible_contacts,point_kinematics


def probe(mj,model,mapping,rig,ref,bindings,free,derivatives,shift):
    B=np.eye(3);p=problem(B,np.zeros(3),[('known',np.eye(3),np.array([2.,-.3,.7]),1.,1.)],2,1)
    x,acc,audit=solve_native(mj,p)
    expected=np.array([1.,-.3/(1+PROFILE['effort_regularization']),.7/(1+PROFILE['effort_regularization'])])
    require(np.max(np.abs(x-expected))<1e-7,'Native optimizer failed independently known bounded solution')
    rows=[]
    for t,offset,label in ((0.,shift-.0001,'supported_neutral'),(5.,shift-.0001,'supported_bend'),(5.,.10,'airborne_bend')):
        d=mj.MjData(model);d.qpos[:]=ref(t);d.qpos[mapping[rig.root]['qpos_address']+2]+=offset;d.time=t
        mj.mj_forward(model,d);mj.mj_subtreeVel(model,d)
        state=(d.qpos.copy(),d.qvel.copy(),float(d.time))
        ctl=BalancePolicy(mj,model,mapping,rig,ref,bindings,free,derivatives,shift)
        ctl.calls=round(t/model.opt.timestep)  # private out-of-order diagnostic only
        error=ctl(mj,np,model,d,np.asarray(ref(t)),bindings)
        native_rows=ctl.pending['contact_proposals']
        if label.startswith('supported'):require(native_rows,'Supported native probe has no contact constraints')
        else:require(not native_rows,'Airborne probe invented support')
        # Check J^T f against native spatial-force mapping, with all free rows included.
        max_mapping=0.
        for c in native_rows:
            point=np.asarray(c['point_world_m']);body=c['body'];force=np.asarray(c['force_world_N'])
            J,_=point_kinematics(mj,model,d,point,body);tau=np.zeros(model.nv)
            mj.mj_applyFT(model,d,force,np.zeros(3),point,body,tau)
            max_mapping=max(max_mapping,float(np.max(np.abs(J.T@force-tau))))
        require(max_mapping<=1e-7,'Contact Jacobian/native load mapping disagree')
        mj.mj_forward(model,d);mj.mj_subtreeVel(model,d)
        snapshot=dict(ctl.pending);ctl.observe(d,np.zeros(3))
        require(np.array_equal(state[0],d.qpos) and np.array_equal(state[1],d.qvel) and state[2]==d.time,'Controller native probe changed physical state/clock')
        require(np.all(d.qfrc_applied==0) and np.all(d.xfrc_applied==0) and np.max(np.abs(d.qfrc_actuator[free]))<1e-12,'Probe injected free-root or external force')
        rows.append({'case':label,'time_s':t,'contact_count':len(native_rows),
                     'maximum_load_mapping_error':max_mapping,'kkt_residual':snapshot['normalized_kkt_residual'],
                     'equation_residual':snapshot['equation_residual_max_N_or_Nm'],
                     'motor_output_error':ctl.max_output_error,'max_motor_fraction':ctl.max_torque_fraction})
    # Actual-state feedback must distinguish a drifting body from the ideal state.
    t=5.;commands=[]
    for vy in (0.,-.05):
        d=mj.MjData(model);d.qpos[:]=ref(t);d.qpos[2]+=shift-.0001;d.qvel[1]=vy;d.time=t
        mj.mj_forward(model,d);mj.mj_subtreeVel(model,d)
        ctl=BalancePolicy(mj,model,mapping,rig,ref,bindings,free,derivatives,shift);ctl.calls=round(t/model.opt.timestep)
        ctl(mj,np,model,d,np.asarray(ref(t)),bindings);commands.append(d.ctrl.copy())
    change=float(np.max(np.abs(commands[0]-commands[1])))
    require(change>1e-5,'Actual COM/velocity perturbation did not affect commands')
    # Check COM Jacobian derivative against copied-configuration finite differences.
    d=mj.MjData(model);q,v,_=derivatives(mj,np,model,ref,2.5);d.qpos[:]=q;d.qvel[:]=v
    mj.mj_forward(model,d);J,b=com_kinematics(mj,model,d,mapping[rig.root]['body_id'])
    eps=1e-5;Js=[]
    for sign in (-1,1):
        scratch=mj.MjData(model);scratch.qpos[:]=q
        mj.mj_integratePos(model,scratch.qpos,v,sign*eps)
        mj.mj_kinematics(model,scratch);mj.mj_comPos(model,scratch)
        j=np.zeros_like(J);mj.mj_jacSubtreeCom(model,scratch,j,mapping[rig.root]['body_id']);Js.append(j)
    diff=float(np.max(np.abs(((Js[1]-Js[0])/(2*eps))@v-b)))
    require(diff<2e-6,'COM acceleration-bias derivative check failed')
    print('BALANCE_POLICY_NATIVE_CONTROLS_VERIFIED simulation_steps=0',flush=True)
    return {'status':'BALANCE_POLICY_NATIVE_CONTROLS_VERIFIED','simulation_steps':0,'cases':rows,
            'native_optimizer_known_solution':x.tolist(),'drift_changes_command_max':change,
            'com_jacobian_derivative_max_error':diff,
            'meaning':'Private state algebra/interface probes; not a successful bend, disturbance recovery or training-data qualification.'}
