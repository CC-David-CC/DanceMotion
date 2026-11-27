"""Experimental whole-body torque policy; no dynamics integration or state repair.

MuJoCo supplies the current state, mass matrix, Jacobians and actual contact
geometry. The optimizer proposes internal motor torques and admissible loads.
Only ctrl is written. Predicted loads/accelerations are compared with the next
refreshed native telemetry, never imposed as applied forces.
"""
from __future__ import annotations
import json, math
import numpy as np
from balance_math import PROFILE,require,array,rays,motor_matrix,problem,solve_native,actuator_commands,add_feedback


def eligible_contacts(mj,model,data,floor_id,names):
    """Use existing floor constraints, not a contact force from the last command.

    A geometrically touching constraint may accept load even when its previous
    force was zero. Positive-distance or inactive contacts are NOT made supports.
    Exact duplicate same-body points are consolidated, with conservative mu.
    """
    result=[]
    for i in range(int(data.ncon)):
        c=data.contact[i];g1,g2=int(c.geom1),int(c.geom2)
        if floor_id not in (g1,g2):
            continue
        distance=float(c.dist);require(math.isfinite(distance),'Nonfinite native contact distance')
        if int(c.efc_address)<0 or distance>PROFILE['contact_dist_max_m']:
            continue
        gid=g2 if g1==floor_id else g1;sign=1. if g1==floor_id else -1.
        normal=sign*np.asarray(c.frame).reshape(3,3)[0]
        point=array(c.pos,(3,),'contact position').copy();normal=array(normal,(3,),'contact normal')
        require(np.linalg.norm(normal-np.array([0.,0.,1.]))<1e-6,'Expected unchanged horizontal floor')
        mu=float(min(c.friction[0],c.friction[1]));require(math.isfinite(mu) and mu>0,'Invalid native friction')
        body=int(model.geom_bodyid[gid]);require(body>0,'Floor contact mapped to world')
        prior=next((r for r in result if r['body']==body and np.linalg.norm(r['point']-point)<=PROFILE['deduplication_distance_m']),None)
        if prior is not None:
            prior['mu']=min(prior['mu'],mu);prior['indices'].append(i);continue
        result.append({'indices':[i],'body':body,'point':point,'normal':normal.copy(),'mu':mu,
                       'geometry':names[gid], 'distance_m':float(c.dist)})
    require(len(result)<=PROFILE['maximum_native_contacts'],'Contact budget exceeded; no contacts silently dropped')
    return result


def point_kinematics(mj,model,data,point,body):
    J=np.zeros((3,model.nv));D=np.zeros_like(J)
    mj.mj_jac(model,data,J,None,point,body)
    mj.mj_jacDot(model,data,D,None,point,body)
    return J,D@data.qvel


def com_kinematics(mj,model,data,root_body):
    mass=float(np.sum(model.body_mass));J=np.zeros((3,model.nv));bias=np.zeros(3)
    mj.mj_jacSubtreeCom(model,data,J,root_body)
    D=np.zeros_like(J)
    for bid in range(1,model.nbody):
        m=float(model.body_mass[bid])
        if m:
            D[:]=0;mj.mj_jacDot(model,data,D,None,data.xipos[bid],bid)
            bias+=(m/mass)*(D@data.qvel)
    return J,bias


class BalancePolicy:
    def __init__(self,mj,model,mapping,rig,reference,bindings,free,derivatives,shift_z,writer=None):
        self.mj,self.model,self.mapping,self.reference=mj,model,mapping,reference
        self.bindings,self.free=bindings,free;self.derivatives=derivatives;self.writer=writer
        self.root=mapping[rig.root]['body_id'];self.root_address=mapping[rig.root]['qpos_address'];self.shift_z=float(shift_z)
        self.S,self.limits,self.dofs=motor_matrix(model.nv,bindings,free)
        self.mass=float(np.sum(model.body_mass));self.weight=self.mass*float(-model.opt.gravity[2])
        require(self.weight>0,'Nonpositive weight')
        self.floor=int(mj.mj_name2id(model,mj.mjtObj.mjOBJ_GEOM,'floor'))
        self.names=[mj.mj_id2name(model,mj.mjtObj.mjOBJ_GEOM,i) for i in range(model.ngeom)]
        self.desired=mj.MjData(model);self.calls=0;self.pending=None
        self.max_kkt=self.max_eq=self.max_output_error=self.max_com_error=0.
        self.max_qacc_prediction_error=0.;self.max_torque_fraction=0.
        self.minimum_contacts=None;self.maximum_contacts=0;self.no_contact_states=0
        self.nonsole_proposal_states=0;self.sum_sq_com_error=0.;self.model_signature=(model.nq,model.nv,model.nu)

    def __call__(self,mj,np_arg,model,data,target,bindings):
        require(model is self.model and bindings==self.bindings,'Wrong controller/model binding')
        require(self.pending is None,'Previous controller output was not observed')
        t=self.calls*float(model.opt.timestep)
        require(abs(float(data.time)-t)<1e-8,'Controller clock is not the simulation clock')
        q,vd,ad=self.derivatives(mj,np,model,self.reference,min(12.,t))
        require(np.array_equal(q,np.asarray(target)),'Controller/reference mismatch')
        error=np.empty(model.nv);mj.mj_differentiatePos(model,error,1.,data.qpos,q)
        # Separate scratch reference for COM/task geometry. Never edit the live state.
        self.desired.qpos[:]=q;self.desired.qpos[self.root_address+2]+=self.shift_z
        self.desired.qvel[:]=vd
        mj.mj_kinematics(model,self.desired);mj.mj_comPos(model,self.desired);mj.mj_comVel(model,self.desired)
        Jd,bd=com_kinematics(mj,model,self.desired,self.root)
        cd=self.desired.subtree_com[self.root].copy();vcd=Jd@vd;acd=Jd@ad+bd
        Jcom,bcom=com_kinematics(mj,model,data,self.root)
        c=data.subtree_com[self.root].copy();vc=Jcom@data.qvel
        com_acc=add_feedback(cd-c,vcd-vc,acd,PROFILE['com_frequency_rad_s'])
        contacts=eligible_contacts(mj,model,data,self.floor,self.names)
        cols=[self.S];contact_j=[];contact_bias=[];basis=[]
        for contact in contacts:
            J,b=point_kinematics(mj,model,data,contact['point'],contact['body'])
            R=rays(contact['normal'],contact['mu']);cols.append(J.T@R*self.weight)
            contact_j.append(J);contact_bias.append(b);basis.append(R)
        G=np.column_stack(cols)
        h=np.asarray(data.qfrc_bias)-np.asarray(data.qfrc_passive)
        Y=np.ascontiguousarray(np.column_stack([G,-h]).T);X=np.empty_like(Y)
        # One multi-RHS native mass solve; exactly the same dynamics for all tasks.
        mj.mj_solveM(model,data,X,Y)
        B=X[:-1].T;bias_acc=X[-1]
        Jpost=np.eye(model.nv)[self.dofs]
        post=add_feedback(error[self.dofs],vd[self.dofs]-data.qvel[self.dofs],ad[self.dofs],PROFILE['posture_frequency_rad_s'])
        root_rot=list(self.free[3:]);Jroot=np.eye(model.nv)[root_rot]
        root_acc=add_feedback(error[root_rot],vd[root_rot]-data.qvel[root_rot],ad[root_rot],PROFILE['root_attitude_frequency_rad_s'])
        tasks=[('posture',Jpost,post,PROFILE['weights']['posture'],10.),
               ('root_attitude',Jroot,root_acc,PROFILE['weights']['root_attitude'],10.),
               ('com',Jcom,com_acc-bcom,PROFILE['weights']['com'],1.)]
        # Same scalar weighting independent of duplicate counts; no hard foot weld.
        if contacts:
            J=np.vstack(contact_j);b=np.concatenate(contact_bias)
            wanted=-PROFILE['contact_velocity_gain_per_s']*(J@data.qvel)-b
            tasks.append(('contact',J,wanted,PROFILE['weights']['contact']/len(contacts),1.))
        p=problem(B,bias_acc,tasks,len(bindings),4*len(contacts))
        x,acc,audit=solve_native(mj,p);tau=self.limits*x[:len(bindings)]
        proposed=[self.weight*R@x[len(bindings)+4*i:len(bindings)+4*i+4] for i,R in enumerate(basis)]
        ma=np.zeros(model.nv);mj.mj_mulM(model,data,ma,acc)
        residual=ma+h-G@x
        eq=float(np.max(np.abs(residual)))
        require(eq<=PROFILE['equation_residual_tolerance_N_or_Nm'],'Whole-body dynamics residual exceeds tolerance')
        for row,force in zip(contacts,proposed):
            n=row['normal'];fn=float(force@n)
            require(fn>=-1e-7 and np.linalg.norm(force-fn*n)<=row['mu']*fn+1e-7,'Proposed load violates native friction cone')
        cmd=actuator_commands(tau,data.qvel,bindings)
        # The only live-state write in this policy.
        for j,ch in enumerate(bindings):data.ctrl[ch['actuator_id']]=cmd[j]
        audit.update({'equation_residual_max_N_or_Nm':eq,
                      'free_root_residual_max_N_or_Nm':float(np.max(np.abs(residual[self.free]))),
                      'time_seconds':float(data.time),'integration_index':self.calls,
                      'actual_com_m':c.tolist(),'desired_com_m':cd.tolist(),
                      'predicted_qacc':acc.tolist(),'requested_motor_torque_Nm':tau.tolist(),
                      'contact_proposals':[{'geometry':r['geometry'],'body':r['body'],'native_indices':r['indices'],
                         'point_world_m':r['point'].tolist(),'normal':r['normal'].tolist(),'mu':r['mu'],
                         'force_world_N':f.tolist()} for r,f in zip(contacts,proposed)],
                      'contact_available_before_command':len(contacts),
                      'no_external_force_injection':True})
        self.pending=audit
        self.max_kkt=max(self.max_kkt,audit['normalized_kkt_residual']);self.max_eq=max(self.max_eq,eq)
        self.max_torque_fraction=max(self.max_torque_fraction,float(np.max(np.abs(tau)/self.limits)))
        self.minimum_contacts=len(contacts) if self.minimum_contacts is None else min(self.minimum_contacts,len(contacts))
        self.maximum_contacts=max(self.maximum_contacts,len(contacts));self.no_contact_states+=not contacts
        self.nonsole_proposal_states+=any(not r['geometry'].startswith('sole_') for r in contacts)
        return error

    def observe(self,data,actual_floor_force):
        require(self.pending is not None,'Observation missing controller command')
        row=self.pending;require(abs(row['time_seconds']-data.time)<1e-12,'Control/native observation time mismatch')
        got=np.asarray([data.actuator_force[b['actuator_id']] for b in self.bindings]);want=np.asarray(row['requested_motor_torque_Nm'])
        output_error=float(np.max(np.abs(got-want)))
        require(output_error<1e-6,'Requested optimized torque differs from refreshed native motor output')
        row['actual_motor_torque_Nm']=got.tolist();row['motor_output_error_max_Nm']=output_error
        row['actual_qacc']=data.qacc.tolist()
        row['acceleration_prediction_error_max']=float(np.max(np.abs(data.qacc-np.asarray(row['predicted_qacc']))))
        row['actual_floor_force_world_N']=np.asarray(actual_floor_force).tolist()
        row['proposed_floor_force_world_N']=np.sum([r['force_world_N'] for r in row['contact_proposals']],axis=0).tolist() if row['contact_proposals'] else [0.,0.,0.]
        com_error=float(np.linalg.norm(np.asarray(row['actual_com_m'])-row['desired_com_m']))
        self.max_com_error=max(self.max_com_error,com_error);self.sum_sq_com_error+=com_error**2
        self.max_output_error=max(self.max_output_error,output_error)
        self.max_qacc_prediction_error=max(self.max_qacc_prediction_error,row['acceleration_prediction_error_max'])
        if self.writer is not None:self.writer.write((json.dumps(row,allow_nan=False,separators=(',',':'))+'\n').encode())
        self.pending=None;self.calls+=1

    def summary(self):
        require(self.pending is None,'Unobserved controller result')
        return {'schema':PROFILE['schema'],'states':self.calls,'maximum_normalized_kkt_residual':self.max_kkt,
                'maximum_equation_residual_N_or_Nm':self.max_eq,'maximum_motor_output_error_Nm':self.max_output_error,
                'maximum_motor_limit_fraction':self.max_torque_fraction,'maximum_com_tracking_error_m':self.max_com_error,
                'com_tracking_rms_m':math.sqrt(self.sum_sq_com_error/self.calls) if self.calls else None,
                'minimum_available_contacts':self.minimum_contacts,'maximum_available_contacts':self.maximum_contacts,
                'no_contact_states':self.no_contact_states,'nonsole_support_proposal_states':self.nonsole_proposal_states,
                'maximum_acceleration_prediction_error':self.max_qacc_prediction_error,
                'meaning':'Proposed rigid-contact acceleration model, not a claim that native soft-contact loads equal proposals.'}
