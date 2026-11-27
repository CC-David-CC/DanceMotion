"""Read recorded desired/actual states; keep moving and stationary criteria apart."""
from __future__ import annotations
import gzip
import math
from arm_reference import DURATION, MOVING_JOINTS, require, specification, validate_specification

# Engineering gates fixed before native execution. Reuse all numeric holding
# bounds where meaningful; apply tracking/upright/contact limits throughout the
# motion, and quietness/support limits only in the final stationary second.
MIN_REACH_FRACTION = .75
NOMINAL_LIMITS = {'root_height_loss_max_m':.10, 'root_tilt_max_deg':10.,
    'joint_rms_error_max_deg':5., 'joint_max_error_max_deg':15.,
    'joint_limit_excess_max_deg':1., 'com_speed_rms_max_m_s':.05,
    'mean_floor_force_min_weight':.85, 'mean_floor_force_max_weight':1.15,
    'maximum_contact_penetration_m':.005, 'foot_landmark_drift_max_m':.02,
    'maximum_tail_saturation_fraction':.05, 'nonsole_force_threshold_N':1.}


def reference_scope(reference_spec=None):
    spec = specification() if reference_spec is None else validate_specification(reference_spec)
    return tuple(spec['moving_joints']), tuple(spec['held_arm_joints'])


def criteria_record(control_criteria: dict, reference_spec=None) -> dict:
    moving, held = reference_scope(reference_spec)
    spec = specification() if reference_spec is None else validate_specification(reference_spec)
    for key, value in NOMINAL_LIMITS.items():
        require(control_criteria[key] == value, 'Inherited numeric bound changed: '+key)
    return {'duration_s':spec['duration_s'], 'full_trajectory_bounds':dict(NOMINAL_LIMITS),
            'active_tracking_window_s':list(spec['active_window_s']),
            'active_tracking_windows_s':spec['active_windows_s'],
            'recovery_window_s':list(spec['recovery_window_s']),
            'peak_reach_minimum_fraction':MIN_REACH_FRACTION,
            'peak_reach_windows_s':spec['peak_hold_windows_s'],
            'moving_joints':list(moving), 'held_arm_joints':list(held),
            'held_arm_rms_bound_deg':NOMINAL_LIMITS['joint_rms_error_max_deg'],
            'meaning':'Every commanded joint must move, track and return; the nonmoving arm also tracks its neutral target; quiet COM only during final rest'}


def moving_verdict(summary: dict, metrics: dict, independent: dict, reference_spec=None) -> dict:
    moving, held = reference_scope(reference_spec)
    spec = specification() if reference_spec is None else validate_specification(reference_spec)
    for key in ('peak_hold_reach_deg','active_per_joint_rms_deg','tail_per_joint_rms_deg'):
        require(set(metrics[key]) == set(moving), 'Missing or extra moving-joint metrics')
    for key in ('active_held_arm_rms_deg','tail_held_arm_rms_deg'):
        require(set(metrics.get(key, {})) == set(held), 'Missing or extra held-arm joint metrics')
    for key in ('peak_hold_reach_deg','active_per_joint_rms_deg','tail_per_joint_rms_deg',
                'active_held_arm_rms_deg','tail_held_arm_rms_deg'):
        require(all(v is None or (isinstance(v,(int,float)) and not isinstance(v,bool)
                    and math.isfinite(v) and v >= 0.) for v in metrics.get(key,{}).values()),
                'Invalid per-joint metric')
    require(all(v is not None for v in metrics['peak_hold_reach_deg'].values()), 'Missing reach metric')
    require(all(math.isfinite(metrics[k]) for k in ('maximum_joint_error_deg',
            'maximum_root_tilt_deg','minimum_pelvis_z_m','saturation_fraction')),
            'Nonfinite trajectory metric')
    require(metrics['maximum_joint_error_deg']>=0 and metrics['maximum_root_tilt_deg']>=0
            and 0<=metrics['saturation_fraction']<=1 and metrics['samples_without_floor_contact_after_settling']>=0,
            'Invalid trajectory metric')
    require(bool(independent), 'Missing independent clearance audit')
    c = NOMINAL_LIMITS
    complete = summary['completed'] and abs(summary['duration_s']-spec['duration_s']) < 1e-8
    tail = summary['tail']; has_tail = tail['samples'] > 0
    checks = {
        'complete_duration': complete,
        'each_joint_moves': all(metrics['peak_hold_reach_deg'][j] >= MIN_REACH_FRACTION*
                               (20. if j.endswith('shoulder') else 30.) for j in moving),
        'each_moving_joint_tracks': all(v is not None and v <= c['joint_rms_error_max_deg']
                                       for v in metrics['active_per_joint_rms_deg'].values()),
        'nonmoving_arm_tracks_neutral': all(v is not None and v <= c['joint_rms_error_max_deg']
                                       for v in metrics.get('active_held_arm_rms_deg',{}).values()),
        'nonmoving_arm_returns': all(v is not None and v <= c['joint_rms_error_max_deg']
                                       for v in metrics.get('tail_held_arm_rms_deg',{}).values()),
        'whole_trajectory_worst_joint_error': metrics['maximum_joint_error_deg'] <= c['joint_max_error_max_deg'],
        'whole_trajectory_upright': metrics['maximum_root_tilt_deg'] <= c['root_tilt_max_deg'],
        'whole_trajectory_height': summary['initial_pelvis_z_m']-metrics['minimum_pelvis_z_m'] <= c['root_height_loss_max_m'],
        'joint_limit_excess': summary['maximum_limit_excess_deg'] <= c['joint_limit_excess_max_deg'],
        'floor_contact_budget': summary['minimum_contact_distance_m'] >= -c['maximum_contact_penetration_m'],
        'self_contact_budget': summary['self_contact_observations']['minimum_gap_capped_m'] >= -.005,
        'independent_capsule_budget': all(v['within_experimental_5mm_contact_budget'] for v in independent.values()),
        'feet_only_support': summary['nonsole_support_samples'] == 0,
        'continuous_floor_contact_after_settling': metrics['samples_without_floor_contact_after_settling'] == 0,
        'feet_not_sliding': summary['foot_landmark_drift_after_half_second_m'] <= c['foot_landmark_drift_max_m'],
        'whole_motion_limited_saturation': metrics['saturation_fraction'] <= c['maximum_tail_saturation_fraction'],
        'final_rest_available': has_tail,
        'final_rest_quiet': has_tail and tail['com_speed_rms_m_s'] <= c['com_speed_rms_max_m_s'],
        'final_rest_support': has_tail and c['mean_floor_force_min_weight'] <= tail['mean_floor_force_N']/summary['weight_N'] <= c['mean_floor_force_max_weight'],
        'each_moving_joint_returns': all(v is not None and v <= c['joint_rms_error_max_deg']
                                        for v in metrics['tail_per_joint_rms_deg'].values())}
    return {'status':'BOUNDED_ARM_MOTION_ESTABLISHED' if all(checks.values()) else 'ARM_MOTION_NOT_ESTABLISHED',
            'passed':all(checks.values()), 'checks':checks,
            'failed_checks':[k for k,v in checks.items() if not v],
            'meaning':'One declared slow arm reference on one engineering mannequin; not general balance/dance or anatomical validation'}


def analyze_recording(mj, np, model, out, summary, reference, bindings, mapping, bridge):
    """No integration/state assignments: recompute target and geodesic errors."""
    raw = (out/summary['trace_file']).read_bytes()
    require(bridge.digest(raw) == summary['trace_sha256'], 'Trace digest mismatch')
    spec = validate_specification(reference.specification())
    moving, held = reference_scope(spec)
    tracked = moving + held
    error = np.empty(model.nv)
    squares = {j:0. for j in tracked}; tails = dict(squares)
    active_counts = {j:0 for j in tracked}
    phases = [{'window_s':list(w), 'samples':0, 'squares':{j:0. for j in tracked}}
              for w in spec['phase_windows_s']]
    reach = {j:0. for j in moving}; active_n = tail_n = seen = no_contact = saturated = 0
    max_error = max_tilt = 0.; min_z = math.inf
    per_joint_dofs = {}
    for ch in bindings:
        per_joint_dofs.setdefault(ch['joint'], []).append(ch['dof_address'])
    with gzip.GzipFile(fileobj=__import__('io').BytesIO(raw)) as stream:
        for line in stream:
            row = bridge.strict_json(line); t = row['time_seconds']
            require(abs(t-seen*summary['timestep_s']) < 1e-8, 'Trace clock mismatch')
            actual = np.asarray(row['qpos'], dtype=float); stored = np.asarray(row['target_qpos'], dtype=float)
            expected = np.asarray(reference(t))
            require(actual.shape == stored.shape == expected.shape == (model.nq,) and
                    np.all(np.isfinite(actual)) and np.all(np.isfinite(stored)) and
                    np.max(np.abs(stored-expected)) < 1e-10, 'Recorded target differs from declared time curve')
            mj.mj_differentiatePos(model, error, 1., actual, expected)
            require(np.all(np.isfinite(error)), 'Nonfinite independent tracking error')
            errs = {j:math.degrees(float(np.linalg.norm(error[dofs]))) for j,dofs in per_joint_dofs.items()}
            worst = max(errs.values())
            # Recompute existing stored aggregate as a recording-integrity check.
            rms = math.sqrt(sum(x*x for x in errs.values())/len(errs))
            require(abs(math.radians(worst)-row['joint_max_error_rad']) < 1e-8 and
                    abs(math.radians(rms)-row['joint_rms_error_rad']) < 1e-8, 'Stored tracking metric disagrees with states')
            max_error = max(max_error,worst); max_tilt = max(max_tilt,row['root_tilt_deg']); min_z=min(min_z,row['pelvis_z_m'])
            require(all(math.isfinite(float(row[k])) for k in ('root_tilt_deg','pelvis_z_m','saturated_channels')),
                    'Nonfinite recorded measurement')
            require(isinstance(row['saturated_channels'], int) and not isinstance(row['saturated_channels'], bool)
                    and 0 <= row['saturated_channels'] <= len(bindings), 'Invalid saturation count')
            require(isinstance(row['active_floor_contacts'], int) and not isinstance(row['active_floor_contacts'], bool)
                    and row['active_floor_contacts'] >= 0, 'Invalid floor-contact count')
            saturated += row['saturated_channels']
            if t >= .5-1e-9 and row['active_floor_contacts'] == 0: no_contact += 1
            if spec['active_window_s'][0]-1e-9 <= t <= spec['active_window_s'][1]+1e-9:
                active_n += 1
            for j in tracked:
                window = spec['active_windows_s'][j] if j in moving else spec['active_window_s']
                if window[0]-1e-9 <= t <= window[1]+1e-9:
                    active_counts[j] += 1
                    squares[j] += errs[j]**2
            if spec['recovery_window_s'][0]-1e-9 <= t <= spec['recovery_window_s'][1]+1e-9:
                tail_n += 1
                for j in tracked: tails[j] += errs[j]**2
            for phase in phases:
                a, b = phase['window_s']
                if a-1e-9 <= t <= b+1e-9:
                    phase['samples'] += 1
                    for j in tracked: phase['squares'][j] += errs[j]**2
            for j in moving:
                a, b = spec['peak_hold_windows_s'][j]
                if a-1e-9 <= t <= b+1e-9:
                    a = mapping[j]['qpos_address']
                    if j.endswith('elbow'):
                        angle = float(actual[a])
                    else:
                        q = actual[a:a+4].copy()
                        if q[0] < 0: q *= -1
                        norm = float(np.linalg.norm(q[1:])); theta = 2*math.atan2(norm,float(q[0]))
                        sign = 1. if j.startswith('left') else -1.
                        angle = sign*theta*float(q[2])/norm if norm > 1e-15 else 0.
                    reach[j] = max(reach[j],math.degrees(angle))
            seen += 1
    require(seen == summary['trace_samples'] == summary['integration_steps']+1, 'Trace coverage mismatch')
    require(abs(t-summary['duration_s']) < 1e-8, 'Final recorded timestamp mismatch')
    return {'samples_recomputed':seen, 'active_samples':active_n, 'tail_samples':tail_n,
            'active_per_joint_rms_deg':{j:math.sqrt(v/active_counts[j]) if active_counts[j] else None for j,v in squares.items() if j in moving},
            'tail_per_joint_rms_deg':{j:math.sqrt(v/tail_n) if tail_n else None for j,v in tails.items() if j in moving},
            'active_held_arm_rms_deg':{j:math.sqrt(squares[j]/active_counts[j]) if active_counts[j] else None for j in held},
            'tail_held_arm_rms_deg':{j:math.sqrt(tails[j]/tail_n) if tail_n else None for j in held},
            'active_per_joint_samples':active_counts,
            'phase_tracking':[{'window_s':p['window_s'], 'samples':p['samples'],
                'per_joint_rms_deg':{j:math.sqrt(v/p['samples']) if p['samples'] else None
                                     for j,v in p['squares'].items()}} for p in phases],
            'peak_hold_reach_deg':reach, 'maximum_joint_error_deg':max_error,
            'maximum_root_tilt_deg':max_tilt, 'minimum_pelvis_z_m':min_z,
            'samples_without_floor_contact_after_settling':no_contact,
            'saturation_fraction':saturated/(seen*len(bindings)),
            'source':'all recorded integration states; target regenerated from its clock; no simulation rerun'}
