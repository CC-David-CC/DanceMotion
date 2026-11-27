"""Constructed test fixtures. NO native engine, contact or balance evidence."""
from __future__ import annotations
import copy,gzip,hashlib,json,math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from joint_timeline import BoundTimeline, inverse, multiply, unit, torso_recipe
from torso_study import bind_shared


def context(root):
    previous,shared=bind_shared(Path(root).resolve())
    ref,metrics,response,q37,ctx,*_=shared
    exp,control,observer,bridge,rig,pp,ground,clip,receipt,xml,profile,geoms,mass,snap,upper,surface=ctx
    mapping={};dofs={};a=d=0
    for index,j in enumerate(rig.order):
        kind=profile[j]['type'];w={'free':7,'ball':4,'hinge':1,'fixed':0}[kind];dw={'free':6,'ball':3,'hinge':1,'fixed':0}[kind]
        mapping[j]={'body_id':index+1,'qpos_address':a if w else None,'qpos_width':w,'kind':kind}
        if kind in ('ball','hinge'):dofs[j]=list(range(d,d+dw))
        a+=w;d+=dw
    nominal=copy.deepcopy(clip['frames'][0]['people'][0]);nominal['id']='physics_dancer_001';nominal['root_position'][:2]=[0.,0.]
    nominal['root_position'][2]+=.001-pp.proxy_minimum_z(geoms,*rig.forward(nominal['local_rotations'],nominal['root_position']))
    model=SimpleNamespace(nq=a,nv=d)
    bindings=[{'joint':j,'dof_address':v} for j,vs in dofs.items() for v in vs]
    return SimpleNamespace(previous=previous,old_ref=ref,old_metrics=metrics,bridge=bridge,rig=rig,pp=pp,profile=profile,geoms=geoms,
                           model=model,mapping=mapping,bindings=bindings,dofs=dofs,neutral=nominal,
                           control=control,policy=shared[7],upper=upper,surface=surface)


def reference(c,recipe=None):return BoundTimeline(c.rig,c.profile,c.mapping,c.pp,c.model.nq,c.neutral,torso_recipe() if recipe is None else recipe)


class ArtificialDifference:
    """Independent quaternion logarithm on constructed arrays; not MuJoCo."""
    def __init__(self,c):self.c=c
    def mj_differentiatePos(self,model,out,dt,actual,expected):
        out[:]=0.
        for j,vs in self.c.dofs.items():
            a=self.c.mapping[j]['qpos_address']
            if self.c.profile[j]['type']=='hinge':out[vs[0]]=(expected[a]-actual[a])/dt
            else:
                q=multiply(inverse(tuple(actual[a:a+4])),unit(tuple(expected[a:a+4])))
                if q[0]<0:q=tuple(-v for v in q)
                n=math.hypot(*q[1:]);angle=2*math.atan2(n,q[0])
                for k,v in enumerate(vs):out[v]=angle*q[k+1]/n/dt if n>1e-15 else 0.


def trace(c,ref,out,modifier=None,end=None,dt=.01):
    duration=ref.specification()['timeline']['duration_s'];end=duration if end is None else end
    steps=round(end/dt);path=Path(out)/'constructed.jsonl.gz';mj=ArtificialDifference(c);err=np.empty(c.model.nv)
    rows=[]
    for i in range(steps+1):
        t=i*dt;target=ref(t);p=ref.person_at(t)
        if modifier is not None:p=modifier(t,p)
        actual=c.pp.encode_qpos(c.rig,p,c.mapping,c.profile,c.model.nq)
        mj.mj_differentiatePos(c.model,err,1.,np.asarray(actual),np.asarray(target))
        rms,worst=c.control.joint_error_metrics(err,c.bindings)
        rows.append({'time_seconds':t,'qpos':actual,'target_qpos':target,'joint_max_error_rad':worst,'joint_rms_error_rad':rms,
                     'root_tilt_deg':0.,'pelvis_z_m':p['root_position'][2],'saturated_channels':0,'active_floor_contacts':4})
    raw=gzip.compress(('\n'.join(json.dumps(r,allow_nan=False,separators=(',',':')) for r in rows)+'\n').encode(),mtime=0)
    path.write_bytes(raw)
    summary={'label':'constructed','completed':end==duration,'timestep_s':dt,'duration_s':end,'integration_steps':steps,'trace_samples':steps+1,
             'canonical_samples':round(end*100)+1,'trace_file':path.name,'trace_sha256':hashlib.sha256(raw).hexdigest(),
             'initial_pelvis_z_m':c.neutral['root_position'][2],'weight_N':686.7,
             'maximum_limit_excess_deg':0.,'minimum_contact_distance_m':0.,'foot_landmark_drift_after_half_second_m':0.,
             'self_contact_observations':{'minimum_gap_capped_m':.006},'nonsole_support_samples':0,
             'pose_assignments_after_initialization':0,'external_forces_or_root_actuators':False,
             'tail':{'samples':round(1/dt)+1 if end==duration else 0,'com_speed_rms_m_s':0. if end==duration else None,'mean_floor_force_N':686.7 if end==duration else None}}
    independent={n:{'samples':summary['canonical_samples'],'minimum_gap_m':.006,'within_experimental_5mm_contact_budget':True}
                 for n in ('original_95_arm_pairs','all_enabled_capsule_pairs')}
    return summary,independent,mj
