"""Read-only extension of the installed ContactObserver via its existing interface.

The original observer remains authoritative for the runner's contact measurements.
Extra points/wrenches, COMs and event labels are streamed separately. There is no
new integration loop and no writing to live dynamics state. A separate MjData is
used exclusively for kinematics of the intended reference.
"""
from __future__ import annotations
import json
import math
from fall_metrics import require, ground_wrench, support_margin, EventLog


def floor_contacts(mj, np, model, data, floor_id, names):
    """Return floor->actor contacts; never count internal contact as support."""
    rows=[]
    for i in range(int(data.ncon)):
        c=data.contact[i]; a,b=int(c.geom1),int(c.geom2)
        if floor_id not in (a,b):
            continue
        other=b if a==floor_id else a
        require(a!=b and 0<=other<len(names), 'Invalid floor contact')
        wrench=np.zeros(6);mj.mj_contactForce(model,data,i,wrench)
        frame=np.asarray(c.frame).reshape(3,3)
        require(np.all(np.isfinite(wrench)) and np.all(np.isfinite(frame))
                and math.isfinite(float(c.dist)) and wrench[0]>=-1e-8, 'Invalid native contact')
        sign=1. if a==floor_id else -1.
        world=sign*(frame.T@wrench[:3]);torque=sign*(frame.T@wrench[3:])
        name=names[other]
        group=('left_foot' if name.startswith('sole_left_') else
               'right_foot' if name.startswith('sole_right_') else 'other_body')
        rows.append({'geometry':name,'group':group,'point_world_m':list(map(float,c.pos)),
                     'distance_m':float(c.dist),'normal_force_N':float(wrench[0]),
                     'active':bool(c.efc_address>=0 and wrench[0]>0.),
                     'force_world_N':world.tolist(),'torque_world_Nm':torque.tolist()})
    return rows


class FallObserver:
    def __init__(self, original, mj, np, mapping, root_name, reference, prefix,
                 criteria, initial_height, writer):
        self.original,self.mj,self.np=original,mj,np
        self.model=original.model;self.floor_id=original.floor_id;self.mapping=mapping
        self.root_body=mapping[root_name]['body_id'];self.reference=reference
        self.writer=writer;self.prefix=prefix;self.index=0
        self.h=float(self.model.opt.timestep)
        self.events=EventLog(criteria,initial_height,self.h)
        self.reference_data=mj.MjData(self.model)
        self.mass=float(np.sum(self.model.body_mass))
        require(self.mass>0.,'Invalid mass')
        # One free root: translational qvel first, then root angular and internal angular velocities.
        root_jid=mapping[root_name]['joint_id'];first=int(self.model.jnt_dofadr[root_jid])
        self.translation_dofs=list(range(first,first+3))
        self.angular_dofs=[i for i in range(self.model.nv) if i not in self.translation_dofs]
        self.names=original.names
        require(self.names[self.floor_id]=='floor','Wrong floor name')
        require(int(self.model.geom_type[self.floor_id])==int(mj.mjtGeom.mjGEOM_PLANE)
                and np.max(np.abs(self.model.geom_pos[self.floor_id]))<1e-12
                and np.max(np.abs(self.model.geom_quat[self.floor_id]-np.array([1.,0.,0.,0.])))<1e-12,
                'This diagnostic requires the unchanged z=0 horizontal ground plane')

    @property
    def states(self):
        return self.original.states

    def measure(self, data, threshold):
        require(self.original.states==self.index,'Contact observer clock differs')
        # Delegate unchanged measured contacts first. Return them unchanged below.
        contact=self.original.measure(data,threshold)
        np,mj,model=self.np,self.mj,self.model
        points=floor_contacts(mj,np,model,data,self.floor_id,self.names)
        wrench=ground_wrench(points)
        require(np.max(np.abs(np.asarray(wrench['force_world_N'])-contact['floor_force_world_N']))<=1e-8,
                'Per-contact floor forces do not sum to the existing observer')
        current={'time_seconds':float(data.time),'qpos':data.qpos.tolist(),
                 'qvel':data.qvel.tolist(),'ctrl':data.ctrl.tolist(),
                 'actuator_force_Nm':data.actuator_force.tolist(),
                 'com_m':data.subtree_com[self.root_body].tolist(),
                 'com_velocity_m_s':data.subtree_linvel[self.root_body].tolist(),
                 'floor_force_world_N':contact['floor_force_world_N'].tolist()}
        # Observation does not require a previous trajectory. Comparisons, when
        # supplied, still cover every prior sample before proceeding.
        if self.prefix is not None:
            if self.index < len(self.prefix.rows):
                if self.prefix.check(self.index,current):
                    print(f'STEP47_FAILED_PREFIX_REPRODUCED states={self.prefix.checked} t={data.time:.7g}s',flush=True)
            else:
                require(self.prefix.report()['passed'],'Observation advanced without a qualified original prefix')
        actual_com=np.sum(model.body_mass[:,None]*data.xipos,axis=0)/self.mass
        require(np.max(np.abs(actual_com-data.subtree_com[self.root_body]))<1e-9,
                'Independent mass-weighted COM disagrees with native subtree COM')
        # Desired-position measurements only. This is NOT the live data object.
        self.reference_data.qpos[:]=self.reference(self.index*self.h)
        mj.mj_kinematics(model,self.reference_data)
        target_com=np.sum(model.body_mass[:,None]*self.reference_data.xipos,axis=0)/self.mass
        require(np.all(np.isfinite(target_com)),'Nonfinite intended COM')
        hull=wrench['load_bearing_contact_hull_xy_m']
        z=float(data.xpos[self.root_body,2])
        tilt=math.degrees(math.acos(max(-1.,min(1.,float(data.xmat[self.root_body,8])))))
        row={'time_seconds':float(data.time),'integration_index':self.index,
             'nominal_time_seconds':self.index*self.h,'pelvis_z_m':z,'root_tilt_deg':tilt,
             'actual_com_world_m':actual_com.tolist(),'desired_com_world_m':target_com.tolist(),
             'com_velocity_world_m_s':current['com_velocity_m_s'],
             'com_speed_m_s':float(np.linalg.norm(data.subtree_linvel[self.root_body])),
             'root_linear_speed_m_s':float(np.linalg.norm(data.qvel[self.translation_dofs])),
             'maximum_angular_dof_speed_rad_s':float(np.max(np.abs(data.qvel[self.angular_dofs]))),
             'active_floor_contacts':contact['active_floor_contacts'],'floor_contacts':points,
             'ground_wrench':wrench,'com_projection_margin_to_contact_hull_m':support_margin(actual_com[:2],hull),
             'desired_com_projection_margin_to_actual_contact_hull_m':support_margin(target_com[:2],hull)}
        self.events.observe(row)
        self.writer.write((json.dumps(row,allow_nan=False,separators=(',',':'))+'\n').encode())
        self.index+=1
        return contact

    def summary(self):
        return self.original.summary()


def native_measurement_probe(mj,np):
    """Zero-step two-box test of contact transforms, grouping, support hull and CoP."""
    xml='''<mujoco><option gravity="0 0 -9.81" cone="elliptic"/><worldbody>
      <geom name="floor" type="plane" size="2 2 .1"/>
      <body pos="-.2 0 .099"><freejoint/><geom name="sole_left_probe" type="box" size=".05 .1 .1" mass="1"/></body>
      <body pos=".2 0 .099"><freejoint/><geom name="sole_right_probe" type="box" size=".05 .1 .1" mass="1"/></body>
      </worldbody></mujoco>'''
    model=mj.MjModel.from_xml_string(xml);data=mj.MjData(model)
    before=(data.qpos.copy(),data.qvel.copy(),float(data.time));mj.mj_forward(model,data)
    names=[mj.mj_id2name(model,mj.mjtObj.mjOBJ_GEOM,i) for i in range(model.ngeom)]
    floor=int(mj.mj_name2id(model,mj.mjtObj.mjOBJ_GEOM,'floor'))
    contacts=floor_contacts(mj,np,model,data,floor,names);w=ground_wrench(contacts)
    left,right=(w['group_force_world_N'][s][2] for s in ('left_foot','right_foot'))
    require(left>0 and right>0 and abs(left-right)<=1e-7*(1+left+right),'Native measurement probe unequal/downward support')
    require(w['hull_dimension']==2 and w['cop_world_xy_m'] is not None
            and math.hypot(*w['cop_world_xy_m'])<1e-8,'Native contact hull/CoP mismatch')
    require(np.array_equal(before[0],data.qpos) and np.array_equal(before[1],data.qvel)
            and data.time==before[2],'Measurement probe integrated/changed state')
    print('FALL_CONTACT_MEASUREMENTS_NATIVE_VERIFIED simulation_steps=0',flush=True)
    return {'status':'FALL_CONTACT_MEASUREMENTS_NATIVE_VERIFIED','simulation_steps':0,
            'case':'two identical boxes, symmetric x, 1 mm prescribed penetration; separate diagnostic model',
            'contact_count':len(contacts),'ground_wrench':w,
            'scope':'Native force-frame, grouping and CoP check only; not mannequin impact or human-fall validation.'}
