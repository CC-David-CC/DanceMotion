"""Fit the initial balance pose against both shoe meshes, then release it under motor control."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.optimize import minimize

from omni_alignment import HERE, run
from pose_admission import first_pose_violation
from world_reference import BODIES
from score_shoe_drift import world_vertices

BASE = HERE/'omni-trunk-physics/source-stance-holds'


def fit_stance(model, initial, target, floating_height):
    data = mj.MjData(model)
    landmarks = [model.body('body_'+name).id for name in BODIES]
    dofs = list(range(6))
    bounds = [(None, None)]*6
    balls = []
    meshes = []
    for side in ('left', 'right'):
        pieces = []
        for i in range(model.ngeom):
            if model.geom(i).name.startswith(f'sole_{side}_'):
                mesh = model.geom_dataid[i]
                start = model.mesh_vertadr[mesh]
                pieces.append((i, model.mesh_vert[start:start+model.mesh_vertnum[mesh]]))
        meshes.append(pieces)
        for name in ('hip','knee','ankle','roll_ankle','mtp'):
            joint = model.joint(f'joint_{side}_{name}')
            adr = int(joint.dofadr[0])
            qi = int(joint.qposadr[0])
            lo,hi = joint.range
            if name == 'hip':
                balls.append((qi,hi))
                dofs.extend(range(adr,adr+3))
                bounds.extend([(None,None)]*3)
            else:
                dofs.append(adr)
                # Start off the knee extension stop to leave room for load compliance.
                bounds.append((lo-initial[qi]+(.02 if name=='knee' else 0),hi-initial[qi]))
    bounds += [(-.15,.15) if floating_height else (0.,0.), (0.,None)]
    velocity = np.zeros(model.nv)

    def measure(x):
        velocity[dofs] = x[:-2]
        data.qpos[:] = initial
        mj.mj_integratePos(model,data.qpos,velocity,1.)
        mj.mj_kinematics(model,data)
        errors = (data.xpos[landmarks]-target).copy()
        errors[:,2] -= x[-2]
        distances = np.linalg.norm(errors,axis=1)*100
        clearance = [min(world_vertices(data,i,v)[:,2].min() for i,v in foot) for foot in meshes]
        angles = [2*np.arctan2(np.linalg.norm(data.qpos[q+1:q+4]),abs(data.qpos[q])) for q,_ in balls]
        return distances, np.array(clearance), np.array([hi for _,hi in balls])-angles

    # SLSQP asks for objective and constraints at many identical points.
    from functools import lru_cache
    @lru_cache(maxsize=128)
    def cached(x):
        return measure(np.asarray(x))
    def objective(x):
        errors = cached(tuple(x))[0]
        return x[-1]+.001*np.mean(errors**2)+.01*np.sum(x[:-2]**2)
    start = np.zeros(len(bounds))
    start[-1] = measure(start)[0].max()
    solution = minimize(objective,start,method='SLSQP',bounds=bounds,
        constraints=[dict(type='ineq',fun=lambda x: np.r_[x[-1]-cached(tuple(x))[0],cached(tuple(x))[2]]),
                     dict(type='eq',fun=lambda x: 100*(cached(tuple(x))[1]+.0002))],
        options=dict(maxiter=220,ftol=1e-7))
    errors, clearance, joint_margin = measure(solution.x)
    feasible = (abs(clearance+.0002).max()<.0001 and joint_margin.min()>-1e-6 and
                errors.max()<solution.x[-1]+.005)
    if not feasible:
        raise RuntimeError(f'Invalid fit: {solution.message}, {clearance}, {errors.max()}')
    return data.qpos.copy(),float(solution.x[-2]),dict(solver_message=solution.message,
        iterations=int(solution.nit),fit_peak_cm=float(errors.max()),shoe_mesh_bottom_m=clearance.tolist())


def inspect(row, floating):
    folder = BASE/row['trial']
    previous = json.loads((folder/'report.json').read_text())
    rig,source = map(Path,(previous['rig'],previous['source']))
    for path,key in [(rig/'actuated_model.xml','rig_sha256'),(source/'motion.npz','source_sha256')]:
        assert sha256(path.read_bytes()).hexdigest()==row[key]
    m = mj.MjModel.from_xml_path(str(rig/'actuated_model.xml'))
    with np.load(folder/'trajectory.npz') as z:
        target = z['expected'][0]
        q0 = z['source_qpos'][0]
        # At the measured loaded ankle location, the knee lies on a sphere of fixed radius.
        last = z['actual'][-1]
        bounds = [100*abs(np.linalg.norm(target[k]-last[a])-np.linalg.norm(last[k]-last[a]))
                  for k,a in [(4,7),(5,8)]]
    q,dz,fit = fit_stance(m,q0,target,floating)
    mode = 'registered-height' if floating else 'original-height'
    out = BASE.parent/'stance-reach'/mode/row['trial']
    head = json.loads((HERE/'omni-alignment/neutral-head.json').read_text())['neutral_ray']
    height = previous['installation_vertical_shift_m']+dz
    run(rig,source,out,True,True,False,False,False,True,hold=True,head_calibration=head,installed_hold=(q,height))
    report = json.loads((out/'report.json').read_text())
    with np.load(out/'trajectory.npz') as z:
        np.testing.assert_allclose(z['expected'][0], target+[0,0,dz], atol=2e-7)
        np.testing.assert_allclose(z['expected'], np.broadcast_to(z['expected'][0],z['expected'].shape), atol=2e-7)
        assert abs(report['fit']['peak_cm']-fit['fit_peak_cm'])<.0001
        violation = first_pose_violation(m,mj.MjData(m),z['qpos'],z['time_s'])
        floor_load = z['load_N'][-1000:,:2].min(axis=0)/(m.body_mass.sum()*9.81)
        fixed_error = np.linalg.norm(z['actual']-target,axis=-1).max()*100
    return dict(trial=row['trial'],mode=mode,source_sha256=row['source_sha256'],rig_sha256=row['rig_sha256'],
                loaded_ankle_knee_lower_bound_left_right_cm=bounds,extra_source_z_cm=dz*100,**fit,
                sim_peak_cm=report['tracking']['peak_cm'],sim_peak_original_registration_cm=fixed_error,
                sole_only_steps=report['sole_only_steps'],steps=report['steps'],
                min_final_second_load_fractions=floor_load.tolist(),first_pose_violation=violation)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--floating-height', action='store_true')
    args = parser.parse_args()
    rows = json.loads((BASE/'checks.json').read_text())['rows']
    with ProcessPoolExecutor(max_workers=3) as pool:
        result = list(pool.map(partial(inspect,floating=args.floating_height),rows))
    path = BASE.parent/'stance-reach'/result[0]['mode']/'checks.json'
    path.write_text(json.dumps(result,indent=2)+'\n')
