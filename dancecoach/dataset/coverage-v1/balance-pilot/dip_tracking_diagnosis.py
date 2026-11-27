"""Locate first and worst world-space misses in an actuated balance on its native clock."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.optimize import minimize

from dip_guided_balance import read
from omni_alignment import HERE
from omni_replay_guides import digest
from world_reference import BODIES, calibrated_head, reference, sample


def misses(delta, times):
    distance=np.linalg.norm(delta,axis=2)
    def event(i,j):
        return dict(time_s=float(times[i]),joint=BODIES[j],mm=float(1000*distance[i,j]),
                    xyz_mm=(1000*delta[i,j]).tolist())
    bad=np.flatnonzero(np.any(distance>=.01,axis=1))
    return dict(first=event(bad[0],distance[bad[0]].argmax()) if len(bad) else None,
                peak=event(*np.unravel_index(distance.argmax(),distance.shape)),
                ticks_with_a_miss=len(bad),per_joint_max_mm=dict(zip(BODIES,(1000*distance.max(0)).tolist())))


def placement_test(errors, times):
    """Bound the peak error achievable by any one horizontal shift, in mm."""
    delta = errors.reshape(-1, 3) * 1000
    xy = delta[:, :2]
    squared = np.einsum('ij,ij->i', delta, delta)
    active = [int(squared.argmax())]
    weights = np.ones(1)
    # A weighted mean of squared errors lower-bounds the worst squared error.
    # Its best translation cancels the weighted mean horizontal residual.
    for _ in range(50):
        subset, norms = xy[active], squared[active]
        def negative_bound(w):
            mean = w @ subset
            return mean @ mean - w @ norms, 2 * subset @ mean - norms
        fit = minimize(negative_bound, weights, jac=True, method='SLSQP',
                       bounds=[(0., 1.)] * len(active),
                       constraints=[dict(type='eq', fun=lambda w: w.sum()-1,
                                         jac=lambda w: np.ones_like(w))],
                       options=dict(ftol=1e-11))
        weights = np.maximum(fit.x, 0)
        weights /= weights.sum()
        mean = weights @ subset
        lower = float(np.sqrt(max(0, weights @ norms - mean @ mean)))
        distances_sq = squared - 2 * (xy @ mean) + mean @ mean
        worst = int(distances_sq.argmax())
        upper = float(np.sqrt(distances_sq[worst]))
        if upper - lower < .001:
            break
        if worst in active:
            raise RuntimeError(f'Unresolved placement bounds {lower}, {upper}')
        active.append(worst)
        weights = np.append(weights, 0)
    else:
        raise RuntimeError('Placement bounds failed to converge')
    def witness(index):
        i, j = divmod(index, len(BODIES))
        return dict(time_s=float(times[i]), joint=BODIES[j])
    return dict(lower_mm=lower, upper_mm=upper, diagnostic_shift_xy_mm=(-mean).tolist(),
                worst=witness(worst), supporting_samples=[dict(**witness(i), weight=float(w))
                for i,w in zip(active,weights,strict=True) if w>1e-6])


def diagnose(row, placement=False):
    n=row['native']
    trial=HERE/n['trial']
    src=HERE/n['source']
    info=read(trial/'report.json')
    rig=Path(info['rig'])/'actuated_model.xml'
    assert digest(rig)==n['physics_sha256'] and digest(src/'motion.npz')==n['original_sha256']
    assert digest(trial/'plan.npz')==n['plan_sha256'] and digest(trial/'native-poses.npz')==n['native_trajectory_sha256']
    model=mj.MjModel.from_xml_path(str(rig))
    data=mj.MjData(model)
    ids=[model.body('body_'+b).id for b in BODIES]
    with np.load(src/'motion.npz') as raw:
        keys,target=reference(model,raw['positions_y_up'],read(src/'generation.json')['fps'])
    target[:,13]=calibrated_head(model,target,info['head_calibration_chest_local'])
    target[:,:,2]+=info['installation_vertical_shift_m']
    with np.load(trial/'plan.npz') as archive:
        plan=archive['qpos']
        np.testing.assert_array_equal(keys,archive['time_s'])
    with np.load(trial/'native-poses.npz') as native:
        t,poses=native['time_s'],native['qpos']
    planned=np.empty((len(t),len(ids),3))
    actual=np.empty_like(planned)
    velocity=np.zeros((len(keys),model.nv))
    for i in range(len(keys)-1):
        mj.mj_differentiatePos(model,velocity[i],keys[i+1]-keys[i],plan[i],plan[i+1])
    for k,(now,pose) in enumerate(zip(t,poses,strict=True)):
        i=min(len(keys)-1,np.searchsorted(keys,now,side='right')-1)
        data.qpos[:]=plan[i]
        mj.mj_integratePos(model,data.qpos,velocity[i],now-keys[i])
        mj.mj_kinematics(model,data)
        planned[k]=data.xpos[ids]
        data.qpos[:]=pose
        mj.mj_kinematics(model,data)
        actual[k]=data.xpos[ids]
    target=sample(keys,target,t)
    both=misses(actual-target,t)
    fit=misses(planned-target,t)
    motor=misses(actual-planned,t)
    for measured,field in [(both,'max_source_error_cm'),(fit,'max_edit_cm'),(motor,'max_plan_error_cm')]:
        np.testing.assert_allclose(measured['peak']['mm'],10*n[field],atol=1e-7,rtol=0)
    i=np.abs(t-both['peak']['time_s']).argmin()
    j=BODIES.index(both['peak']['joint'])
    result = dict(build=n['build'],trial=n['trial'],original_sha256=n['original_sha256'],
                native_sha256=n['native_trajectory_sha256'],native_states=len(t),contact=n['first_pose_violation'],
                generated_to_actual=both,generated_to_plan=fit,plan_to_actual=motor,
                at_peak=dict(plan_minus_target_xyz_mm=(1000*(planned-target)[i,j]).tolist(),
                             actual_minus_plan_xyz_mm=(1000*(actual-planned)[i,j]).tolist()))
    if placement:
        stance = src.parent.name.split('-')[0]
        assert stance in ('left','right')
        start, end = n['upright_clear_hold_s']
        hold = (t>=start) & (t<=end)
        result['fixed_xy_placement'] = placement_test(actual-target, t)
        result['hold_s'] = [start,end]
        result['hold_horizontal_excursion_from_first_mm'] = {}
        for part in ('ankle','toe'):
            idx = BODIES.index(stance+'_'+part)
            excursions = {}
            for name, positions in [('generated', target), ('actuated', actual)]:
                path = positions[hold,idx,:2]
                excursions[name] = float(1000*np.linalg.norm(path-path[0],axis=1).max())
            result['hold_horizontal_excursion_from_first_mm'][part] = excursions
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('comparison',type=Path)
    parser.add_argument('--placement',action='store_true')
    args=parser.parse_args()
    rows=[diagnose(r,args.placement) for r in read(args.comparison) if r['fit_generated'] and 'native' in r]
    suffix='-placement' if args.placement else '-diagnosis'
    result=args.comparison.with_name(args.comparison.stem+suffix+'.json')
    result.write_text(json.dumps(rows,indent=2)+'\n')
    for r in rows:
        print(r['build'],[(r[k][s]['joint'],round(r[k][s]['mm'],2),r[k][s]['time_s']) if r[k][s] else None
                          for k in ('generated_to_plan','plan_to_actual','generated_to_actual') for s in ('first','peak')])
