"""Estimate support pressure for a pose fit to the frozen generated landmarks."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial import ConvexHull

from dip_guided_balance import read
from omni_alignment import HERE
from omni_replay_guides import digest
from world_reference import BODIES, calibrated_head, reference


def pressure_at_floor(model, data, body, acceleration):
    data.qacc[:] = acceleration
    required = np.empty(model.nv)
    mj.mj_rne(model,data,1,required)
    position = np.empty((3,model.nv))
    rotation = np.empty_like(position)
    mj.mj_jac(model,data,position,rotation,np.zeros(3),body)
    # Resolve the six unactuated coordinates into a world wrench at the floor origin.
    mapping = np.column_stack((position[:,:6].T,rotation[:,:6].T))
    fx,fy,fz,mx,my,mz = np.linalg.solve(mapping,required[:6])
    if fz <= 0:
        return None
    return np.array([-my,mx])/fz


def outside_distance(points,polygon):
    eq = ConvexHull(polygon).equations
    inside = np.max(points@eq[:,:2].T+eq[:,2],axis=1)<=1e-10
    edge = np.roll(polygon,-1,axis=0)-polygon
    diff = points[:,None]-polygon
    fraction = np.clip(np.einsum('nij,ij->ni',diff,edge)/np.sum(edge**2,axis=1),0,1)
    distance = np.linalg.norm(diff-fraction[:,:,None]*edge,axis=2).min(axis=1)
    return np.where(inside,0.,distance)


def assess(row):
    trial = HERE/row['native']['trial']
    prep = trial.parent/row['planner']/'plan.npz'
    assert digest(prep)==read(trial/'check.json')['input_plan_sha256']
    report = read(trial/'report.json')
    rig = Path(report['rig'])/'actuated_model.xml'
    assert digest(rig)==row['rig_sha256']
    model = mj.MjModel.from_xml_path(str(rig))
    data = mj.MjData(model)
    ids = [model.body('body_'+name).id for name in BODIES]
    source = HERE/row['source']
    assert digest(source/'motion.npz')==row['source_sha256']
    with np.load(source/'motion.npz') as z:
        times,target = reference(model,z['positions_y_up'],read(source/'generation.json')['fps'])
    target[:,13] = calibrated_head(model,target,report['head_calibration_chest_local'])
    target[:,:,2] += report['installation_vertical_shift_m']
    with np.load(prep) as z:
        np.testing.assert_array_equal(times,z['time_s'])
        poses,hull = z['source_fit_qpos'],z['loaded_contact_polygon_xy']
    # Central velocities on the source clock. Only interior hold samples are scored.
    dt = times[1]-times[0]
    velocities = np.zeros((len(times),model.nv))
    for i in range(1,len(times)-1):
        mj.mj_differentiatePos(model,velocities[i],2*dt,poses[i-1],poses[i+1])
    acceleration = np.gradient(velocities,dt,axis=0)
    low,high = row['control']['source_hold_s']
    hold = np.flatnonzero((times>=low)&(times<high))
    assert len(hold)>1 and hold[0]>=2 and hold[-1]<len(poses)-2
    points,errors = [],[]
    for i in hold:
        data.qpos[:] = poses[i]
        data.qvel[:] = velocities[i]
        mj.mj_forward(model,data)
        points.append(pressure_at_floor(model,data,ids[0],acceleration[i]))
        errors.append(np.linalg.norm(data.xpos[ids]-target[i],axis=1).max())
    # Static inverse dynamics on the same pose must yield the center-of-mass projection.
    data.qvel[:] = 0
    mj.mj_forward(model,data)
    np.testing.assert_allclose(pressure_at_floor(model,data,ids[0],np.zeros(model.nv)),
                               data.subtree_com[ids[0],:2],atol=1e-9,rtol=0)
    valid = [point for point in points if point is not None]
    distances = outside_distance(np.array(valid),hull)*1000 if valid else np.array([])
    return dict(source=row['source'],build=row['build'],direction=row['direction'],plan_input_sha256=digest(prep),
                source_sha256=row['source_sha256'],rig_sha256=row['rig_sha256'],hold_s=[low,high],
                source_samples=len(hold),positive_vertical_force=len(valid),pressure_in_polygon=int((distances==0).sum()),
                peak_pressure_outside_mm=float(distances.max()) if valid else None,
                median_pressure_outside_mm=float(np.median(distances)) if valid else None,
                max_pose_fit_error_mm=float(1000*max(errors)))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    f = parser.parse_args().folder.resolve()
    study = f/'source-planner-results.json'
    rows = [assess(r) for r in read(study)['results'] if not r['follow_pelvis'] and 'native' in r]
    assert len(rows)==6
    (f/'source-pressure-audit.json').write_text(json.dumps(dict(comparison_sha256=digest(study),
        method='Inverse dynamics of the unconstrained 20 Hz source pose fit. Signed floor wrench compared with the initial loaded stance-shoe polygon on the source hold. Approximation conditional on fit, smoothness and fixed support area.',
        rows=rows),indent=2)+'\n')
