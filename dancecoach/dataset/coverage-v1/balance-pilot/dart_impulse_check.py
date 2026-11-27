"""Reproduce an actuated take and compare native state changes to external impulses and work."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tempfile
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from equilibrium_stance import installed_commands
from dart_physics import audit as audit_motion, run
from dart_prompt_check import inspect_trial


class BalanceAudit:
    def __init__(self, initial):
        self.initial = initial
        self.previous_velocity = None
        self.states = []
        self.steps = []

    def state(self, model, pose, velocity):
        s = self.state_data
        s.qpos[:] = pose
        s.qvel[:] = velocity
        mj.mj_fwdPosition(model, s)
        mj.mj_fwdVelocity(model, s)
        mj.mj_subtreeVel(model, s)
        mj.mj_energyVel(model, s)
        center = s.subtree_com[self.root]
        momentum = self.mass * s.subtree_linvel[self.root]
        angular = s.subtree_angmom[self.root] + np.cross(center, momentum)
        energy = s.energy[1] - self.mass * (center @ model.opt.gravity)
        return np.r_[momentum, angular, energy]

    def __call__(self, model, d, step):
        if step == 0:
            self.state_data = mj.MjData(model)
            self.root = model.body('body_pelvis').id
            self.floor = model.geom('floor').id
            self.mass = float(model.body_mass.sum())
            self.soles = [[i for i in range(model.ngeom) if model.geom(i).name.startswith('sole_'+side)]
                          for side in ('left','right')]
            assert model.body_subtreemass[self.root] == self.mass or np.isclose(model.body_subtreemass[self.root],self.mass)
            assert model.jnt_type[0] == mj.mjtJoint.mjJNT_FREE and not np.any(model.dof_damping[:6])
            assert not model.neq and not model.nmocap and not np.any(model.body_gravcomp)
            assert not model.opt.viscosity and not model.opt.density
            self.previous_velocity = np.zeros(model.nv)
            self.states.append(self.state(model, self.initial, self.previous_velocity))
        assert not np.any(d.qfrc_applied) and not np.any(d.xfrc_applied)
        assert not np.any(d.qfrc_actuator[:6]) and not np.any(d.qfrc_passive[:6])
        dt = model.opt.timestep
        # mj_step has updated qpos and qvel. The contact solver arrays still describe the step just taken.
        gravity = self.mass * model.opt.gravity
        external = gravity.copy()
        torque = np.cross(self.state_data.subtree_com[self.root], gravity)
        loads = np.zeros(2)
        for i,c in enumerate(d.contact):
            if self.floor not in c.geom:
                continue
            first,second = map(int,c.geom)
            geom = second if first == self.floor else first
            side = next((j for j,soles in enumerate(self.soles) if geom in soles), None)
            wrench = np.empty(6)
            mj.mj_contactForce(model,d,i,wrench)
            if side is not None:
                loads[side] += wrench[0]
            # Contact axes are stored as rows. The reported wrench acts on geom2.
            frame = c.frame.reshape(3,3).T * (1 if first == self.floor else -1)
            force = frame @ wrench[:3]
            external += force
            torque += np.cross(c.pos,force) + frame @ wrench[3:]
        gap = np.zeros(2)
        for side in np.flatnonzero(loads == 0):
            gap[side] = min(mj.mj_geomDistance(model,self.state_data,self.floor,g,.1,None) for g in self.soles[side])
        v = (self.previous_velocity + d.qvel) / 2
        work = dt * np.array([v @ f for f in (d.qfrc_actuator, d.qfrc_passive, d.qfrc_constraint)])
        self.steps.append(np.r_[dt*external,dt*torque,work,loads,gap])
        self.states.append(self.state(model,d.qpos,d.qvel))
        self.previous_velocity = d.qvel.copy()


def summarize(audit, dt):
    steps,states = np.array(audit.steps),np.array(audit.states)
    predicted = np.column_stack([steps[:,:6],steps[:,6:9].sum(axis=1)])
    change = np.diff(states,axis=0)
    residual = change - predicted
    def vector(columns):
        res = residual[:,columns]
        return dict(final_residual=np.sum(res,axis=0).tolist(),
                    max_cumulative_residual=float(np.linalg.norm(res.cumsum(axis=0),axis=1).max()),
                    max_step_residual=float(np.linalg.norm(res,axis=1).max()),
                    sum_step_residual_norm=float(np.linalg.norm(res,axis=1).sum()),
                    sum_external_impulse_norm=float(np.linalg.norm(predicted[:,columns],axis=1).sum()))
    zero = np.flatnonzero(steps[:,9:11].min(axis=1) == 0)
    events=[]
    for i in zero:
        events.append(dict(time_s=float(i*dt),left_right_load_N=steps[i,9:11].tolist(),
                           unloaded_sole_gap_mm=(1000*steps[i,11:]).tolist(),
                           linear_impulse_residual_Ns=residual[i,:3].tolist(),
                           angular_impulse_residual_Nms=residual[i,3:6].tolist(),
                           work_residual_J=float(residual[i,6])))
    result=dict(timestep_s=dt,steps=len(steps),total_mass_kg=audit.mass,linear_Ns=vector(slice(0,3)),
                angular_about_world_origin_Nms=vector(slice(3,6)),events=events,
                work_J=dict(actuator_passive_constraint=steps[:,6:9].sum(axis=0).tolist(),
                            absolute_work_sum=float(abs(steps[:,6:9]).sum()),
                            energy_change=float(change[:,6].sum()),residual=float(residual[:,6].sum()),
                            max_cumulative_residual=float(abs(residual[:,6].cumsum()).max())))
    return steps,states,result


def replay(folder, dt, destination):
    report=json.loads((folder/'report.json').read_text())
    rig=Path(report['rig'])
    with np.load(folder/'plan.npz') as f:
        keys,initial,motors=f['qpos'],installed_commands(folder,f),f['torque_nm']
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp)
        tree=ET.parse(rig/'actuated_model.xml')
        tree.find('option').set('timestep',str(dt))
        tree.write(root/'actuated_model.xml')
        (root/'report.json').write_bytes((rig/'report.json').read_bytes())
        audit=BalanceAudit(keys[0])
        run(root,Path(report['source']),root/'replay',True,False,False,False,False,True,motion_contacts=True,
            moving_start=(keys[0],initial,report['installation_vertical_shift_m'],report['loaded_start_transition_s']),
            prepared_qpos=keys,planned_torques=motors,head_calibration=report['head_calibration_chest_local'],step_observer=audit)
        steps,states,result=summarize(audit,dt)
        original=mj.MjModel.from_xml_path(str(rig/'actuated_model.xml'))
        result['original_timestep_s']=original.opt.timestep
        if dt==original.opt.timestep:
            with np.load(folder/'native-poses.npz') as a,np.load(root/'replay/native-poses.npz') as b:
                np.testing.assert_array_equal(a['qpos'],b['qpos'])
            with np.load(folder/'trajectory.npz') as a:
                np.testing.assert_allclose(a['load_N'][:,:2],steps[:,9:11],atol=1e-9,rtol=0)
            result['reproduced_original_native_poses_and_loads']=True
        with np.load(root/'replay/trajectory.npz') as src:
            result['peak_sampled_tracking_mm']=float(1000*np.linalg.norm(src['actual']-src['generated'],axis=-1).max())
            with np.load(folder/'trajectory.npz') as original_trace:
                np.testing.assert_allclose(src['time_s'],original_trace['time_s'],atol=1e-9)
                result['peak_change_from_original_50hz_world_mm']=float(1000*np.linalg.norm(src['actual']-original_trace['actual'],axis=-1).max())
        destination.mkdir(exist_ok=True,parents=True)
        name=f'{dt*1e6:g}us'
        if dt!=original.opt.timestep:
            copy=destination/name
            copy.mkdir(exist_ok=True)
            for item in ['actuated_model.xml','report.json']:
                shutil.copy2(root/item,copy/item)
            physical=copy/'native'
            shutil.copytree(root/'replay',physical,dirs_exist_ok=True)
            replay_report=json.loads((physical/'report.json').read_text())
            replay_report['rig']=str(copy)
            (physical/'report.json').write_text(json.dumps(replay_report,indent=2)+'\n')
            shutil.copy2(folder/'plan.npz',physical/'plan.npz')
            source=Path(report['source'])
            full=inspect_trial(audit_motion(source,copy,physical),json.loads((source/'generation.json').read_text())['action'])
            result['native_motion_check']=dict(full,build=folder.name)
        np.savez_compressed(destination/(name+'.npz'),states=states,steps=steps)
        result.update(original_trial=str(folder),plan_sha256=sha256((folder/'plan.npz').read_bytes()).hexdigest(),
                      original_xml_sha256=sha256((rig/'actuated_model.xml').read_bytes()).hexdigest(),
                      states_columns='world linear momentum XYZ, angular momentum XYZ about world origin, kinetic plus gravitational potential energy',
                      steps_columns='external impulse XYZ, angular impulse XYZ, motor/passive/constraint work, left/right normal loads, unloaded sole gaps (m)')
        (destination/(name+'.json')).write_text(json.dumps(result,indent=2)+'\n')


def comparison(folder):
    """Compare the numerical resolutions using a common physical clock and original generated source."""
    destination=folder/'impulse-check'
    files=sorted(destination.glob('*us.json'),key=lambda p:-float(p.stem[:-2]))
    rows=[]
    last=None
    for file in files:
        r=json.loads(file.read_text())
        same=r['timestep_s']==r['original_timestep_s']
        trajectory=folder if same else destination/file.stem/'native'
        with np.load(trajectory/'trajectory.npz') as data:
            world=data['actual']
            times=data['time_s']
            loads=data['load_N'][:,:2]
        with np.load(file.with_suffix('.npz')) as data:
            np.testing.assert_allclose(data['steps'][:,9:11],loads,atol=1e-8,rtol=0)
        block=round(.02/r['timestep_s'])
        mean_loads=loads.reshape(-1,block,2).mean(axis=1)
        if last is not None:
            np.testing.assert_allclose(last[0],times,atol=1e-10,rtol=0)
        field=lambda k:r[k]['sum_step_residual_norm']/r[k]['sum_external_impulse_norm']
        rows.append(dict(timestep_ms=1000*r['timestep_s'],steps=r['steps'],zero_load_ticks=len(r['events']),
                         minimum_left_right_load_N=loads.min(axis=0).tolist(),
                         peak_50hz_joint_change_from_preceding_resolution_mm=None if last is None else
                         float(1000*np.linalg.norm(world-last[1],axis=-1).max()),
                         rms_change_in_20ms_mean_left_right_force_N=None if last is None else
                         np.sqrt(np.mean((mean_loads-last[2])**2,axis=0)).tolist(),
                         peak_change_in_20ms_mean_left_right_force_N=None if last is None else
                         np.abs(mean_loads-last[2]).max(axis=0).tolist(),
                         cumulative_linear_impulse_peak_residual_Ns=r['linear_Ns']['max_cumulative_residual'],
                         cumulative_angular_impulse_peak_residual_Nms=r['angular_about_world_origin_Nms']['max_cumulative_residual'],
                         linear_relative_residual=field('linear_Ns'),angular_relative_residual=field('angular_about_world_origin_Nms'),
                         energy_final_residual_J=r['work_J']['residual'],energy_worst_running_residual_J=r['work_J']['max_cumulative_residual'],
                         absolute_work_J=r['work_J']['absolute_work_sum']))
        last=(times,world,mean_loads)
    (destination/'convergence.json').write_text(json.dumps(dict(
        trial=str(folder),relative_residual='Sum of norms of per-step change minus external impulse, divided by sum of external impulse norms.',
        resolutions=rows),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial',type=Path)
    parser.add_argument('timestep',type=float,nargs='?')
    args=parser.parse_args()
    if args.timestep is None:
        comparison(args.trial.resolve())
    else:
        replay(args.trial.resolve(),args.timestep,args.trial.resolve()/'impulse-check')
