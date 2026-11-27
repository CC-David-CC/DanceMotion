"""Fall observations are separate from motion success and recording termination.

Pure measurement arithmetic. No engine, controller, renderer or state repair.
A contact-point hull/COM projection is a diagnostic, NOT a dynamic-stability test.
"""
from __future__ import annotations
import math

EVENT_LIMITS = {
    'meaningful_contact_force_N': 1.0,
    'quiet_com_speed_m_s': .05,
    'quiet_root_linear_speed_m_s': .05,
    'quiet_angular_dof_speed_rad_s': .1,
    'quiet_dwell_s': .5,
}
# Reproduction budgets, not posture/contact acceptance criteria.
PREFIX_ABS_TOL = {
    'qpos': 1e-10, 'qvel': 1e-9, 'ctrl': 1e-7,
    'actuator_force_Nm': 1e-7, 'com_m': 1e-10,
    'com_velocity_m_s': 1e-9, 'floor_force_world_N': 1e-6,
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def finite_vector(value, width, name):
    require(isinstance(value, (list, tuple)) and len(value) == width, 'Invalid '+name)
    require(all(isinstance(x, (int, float)) and not isinstance(x, bool)
                and math.isfinite(x) for x in value), 'Nonfinite '+name)
    return tuple(float(x) for x in value)


def hull_xy(points):
    """Counter-clockwise convex hull; collinear data retain their two endpoints."""
    points = sorted(set(finite_vector(list(p), 2, 'contact point') for p in points))
    if len(points) < 3:
        return points
    def cross(o, a, b):
        return (a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0])
    def half(seq):
        out = []
        for p in seq:
            while len(out) > 1 and cross(out[-2], out[-1], p) <= 0:
                out.pop()
            out.append(p)
        return out
    return half(points)[:-1] + half(reversed(points))[:-1]


def support_margin(point, hull):
    """Positive inside; minimum inward edge distance. Undefined for point/line hulls."""
    point = finite_vector(list(point), 2, 'COM projection')
    if len(hull) < 3:
        return None
    gaps = []
    for a, b in zip(hull, hull[1:]+hull[:1]):
        dx, dy = b[0]-a[0], b[1]-a[1]
        length = math.hypot(dx, dy)
        require(length > 0, 'Duplicate hull vertex')
        gaps.append((dx*(point[1]-a[1])-dy*(point[0]-a[0]))/length)
    return min(gaps)


def cross3(a, b):
    return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]


def ground_wrench(contacts):
    """Sum floor->actor wrenches at world origin and find planar z=0 CoP.

    Every contact includes its actual world point (including small negative z).
    Free contact torque is included, not discarded. Internal self-contact is absent.
    """
    force = [0., 0., 0.]; moment = [0., 0., 0.]
    grouped = {k: [0., 0., 0.] for k in ('left_foot', 'right_foot', 'other_body')}
    points = []
    for c in contacts:
        f = finite_vector(c['force_world_N'], 3, 'ground force')
        p = finite_vector(c['point_world_m'], 3, 'ground point')
        torque = finite_vector(c['torque_world_Nm'], 3, 'ground torque')
        normal = c['normal_force_N']
        require(math.isfinite(normal) and normal >= -1e-8, 'Invalid normal force')
        require(c['group'] in grouped, 'Unknown ground contact group')
        contribution = cross3(p, f)
        for i in range(3):
            force[i] += f[i]; moment[i] += contribution[i]+torque[i]
            grouped[c['group']][i] += f[i]
        if c['active'] and normal > EVENT_LIMITS['meaningful_contact_force_N']:
            points.append(p[:2])
    hull = hull_xy(points)
    cop = [-moment[1]/force[2], moment[0]/force[2]] if force[2] > 1. else None
    return {'force_world_N': force, 'moment_about_world_origin_Nm': moment,
            'group_force_world_N': grouped, 'cop_world_xy_m': cop,
            'load_bearing_contact_hull_xy_m': hull,
            'hull_dimension': 2 if len(hull) >= 3 else (1 if len(hull) == 2 else (0 if hull else None))}


class PrefixCheck:
    """Validate each original state before allowing observation beyond its endpoint."""
    def __init__(self, rows, dt, stop_time):
        require(rows and dt > 0 and math.isfinite(dt), 'Empty/invalid prefix')
        require(all(abs(float(r['time_seconds'])-i*dt) < 1e-8 for i,r in enumerate(rows)), 'Original prefix clock')
        require(abs(rows[-1]['time_seconds']-stop_time) < 1e-10, 'Original prefix endpoint')
        self.rows, self.dt, self.checked = rows, dt, 0
        self.max_delta = {k: 0. for k in PREFIX_ABS_TOL}
        self.bitwise_values_equal = True

    def check(self, index, current):
        require(index == self.checked, 'Prefix comparison skipped/reordered a state')
        if index >= len(self.rows):
            return False
        expected = self.rows[index]
        require(abs(current['time_seconds']-expected['time_seconds']) < 1e-10, 'Prefix time differs')
        for key, tol in PREFIX_ABS_TOL.items():
            a, b = expected[key], current[key]
            require(isinstance(a, list) and isinstance(b, list) and len(a) == len(b) and a, 'Prefix shape differs: '+key)
            a=finite_vector(a,len(a),key); b=finite_vector(b,len(b),key)
            delta=max(abs(x-y) for x,y in zip(a,b))
            self.max_delta[key] = max(self.max_delta[key], delta)
            self.bitwise_values_equal &= a == b
            require(delta <= tol, f'Failed prefix reproduction: {key}, state {index}, delta={delta}')
        self.checked += 1
        return self.checked == len(self.rows)

    def report(self):
        return {'passed': self.checked == len(self.rows), 'states_checked': self.checked,
                'required_states': len(self.rows), 'last_original_time_s': self.rows[-1]['time_seconds'],
                'maximum_absolute_differences': dict(self.max_delta),
                'all_compared_values_exactly_equal': self.bitwise_values_equal,
                'absolute_tolerances': dict(PREFIX_ABS_TOL),
                'scope': 'Every original integration state: qpos, qvel, commands, motor forces, COM state and floor reaction.'}


class EventLog:
    """First-occurrence observations; a later recovery never erases an earlier fall."""
    def __init__(self, criteria, initial_height, dt):
        self.criteria = dict(criteria); self.initial_height = initial_height; self.dt = dt
        self.events = {}; self.states = 0; self.quiet_start = None
        self.minimum_margin = None; self.peak_nonsole_force = 0.

    def add(self, key, row, **detail):
        if key not in self.events:
            self.events[key] = {'time_seconds': row['time_seconds'], 'integration_index': row['integration_index'], **detail}

    def observe(self, row):
        require(row['integration_index'] == self.states, 'Observation clock skipped')
        t = float(row['time_seconds']); index = self.states
        require(math.isfinite(t) and abs(t-index*self.dt) < 1e-8, 'Observation time mismatch')
        for k in ('pelvis_z_m','root_tilt_deg','com_speed_m_s','root_linear_speed_m_s','maximum_angular_dof_speed_rad_s'):
            require(math.isfinite(row[k]), 'Nonfinite event measurement: '+k)
        self.states += 1
        z, tilt = row['pelvis_z_m'], row['root_tilt_deg']
        if tilt > self.criteria['root_tilt_max_deg']:
            self.add('first_nominal_tilt_limit_exceeded', row, tilt_deg=tilt)
        if z < self.initial_height-self.criteria['root_height_loss_max_m']:
            self.add('first_nominal_height_loss_limit_exceeded', row, pelvis_z_m=z)
        if z < self.criteria['fall_root_height_m'] or tilt > self.criteria['fall_tilt_deg']:
            self.add('first_original_fall_cutoff_crossing', row, pelvis_z_m=z, tilt_deg=tilt,
                     conditions={'height':z < self.criteria['fall_root_height_m'], 'tilt':tilt > self.criteria['fall_tilt_deg']})
        meaningful = [c for c in row['floor_contacts'] if c['active'] and c['normal_force_N'] > 1.]
        nonsole = [c for c in meaningful if c['group'] == 'other_body']
        if nonsole:
            self.peak_nonsole_force = max(self.peak_nonsole_force, max(c['normal_force_N'] for c in nonsole))
            self.add('first_nonsole_floor_load_gt_1N', row,
                     geometries=sorted({c['geometry'] for c in nonsole}),
                     peak_contact_normal_force_N=max(c['normal_force_N'] for c in nonsole))
        if t >= .5-1e-12:
            if row['active_floor_contacts'] == 0:
                self.add('first_no_floor_contact_after_settling', row)
            margin = row['com_projection_margin_to_contact_hull_m']
            if margin is not None:
                require(math.isfinite(margin), 'Nonfinite contact-hull margin')
                self.minimum_margin = margin if self.minimum_margin is None else min(margin,self.minimum_margin)
                if margin < -1e-9:
                    self.add('first_com_projection_outside_contact_hull', row, margin_m=margin,
                             meaning='Diagnostic only; not a sufficient dynamic-fall detector.')
        quiet = ('first_original_fall_cutoff_crossing' in self.events and bool(nonsole)
                 and row['com_speed_m_s'] <= EVENT_LIMITS['quiet_com_speed_m_s']
                 and row['root_linear_speed_m_s'] <= EVENT_LIMITS['quiet_root_linear_speed_m_s']
                 and row['maximum_angular_dof_speed_rad_s'] <= EVENT_LIMITS['quiet_angular_dof_speed_rad_s'])
        if not quiet:
            self.quiet_start = None
        elif self.quiet_start is None:
            self.quiet_start = t
        if quiet and t-self.quiet_start >= EVENT_LIMITS['quiet_dwell_s']-1e-9:
            self.add('first_low_generalized_speed_dwell_after_fall', row,
                     interval_start_s=self.quiet_start, dwell_s=t-self.quiet_start,
                     meaning='Low measured speeds with nonsole support; not a recovery, human-rest or impact-validity certificate.')

    def report(self, end_time):
        fall = self.events.get('first_original_fall_cutoff_crossing')
        return {'events': dict(self.events), 'states_observed': self.states,
                'fall_detected': fall is not None,
                'post_fall_observation_s': max(0.,end_time-fall['time_seconds']) if fall else None,
                'nonsole_landing_observed': 'first_nonsole_floor_load_gt_1N' in self.events,
                'low_motion_dwell_observed': 'first_low_generalized_speed_dwell_after_fall' in self.events,
                'minimum_com_projection_margin_to_contact_hull_m': self.minimum_margin,
                'peak_single_nonsole_contact_normal_force_N': self.peak_nonsole_force,
                'event_limits': dict(EVENT_LIMITS),
                'fall_semantics': 'Original 0.55 m/60 degree cutoff crossings, not the onset of imbalance.',
                'controller_semantics': 'Original powered target schedule continues unchanged; no new fall/recovery policy.'}


def outcomes(trial, events, independent):
    """Observation completion, behavior and proxy quality never collapse into one pass."""
    ev = events['events']; fall = ev.get('first_original_fall_cutoff_crossing')
    record_ok = trial['completed'] and events['states_observed'] == trial['trace_samples']
    quality_checks = {
        'floor_within_original_5mm_budget': trial['minimum_contact_distance_m'] >= -.005,
        'self_contact_within_original_5mm_budget': trial['self_contact_observations']['minimum_gap_capped_m'] >= -.005,
        'independent_capsules_within_original_5mm_budget': all(v['within_experimental_5mm_contact_budget'] for v in independent.values()),
        'joint_limits_within_original_1degree_budget': trial['maximum_limit_excess_deg'] <= 1.,
        'no_external_support_or_state_overwrite': trial['pose_assignments_after_initialization']==0 and not trial['external_forces_or_root_actuators'],
    }
    return {'observation_completed':bool(record_ok), 'fall_event_preserved': fall is not None,
            'aftermath_recorded':bool(record_ok and fall and events['post_fall_observation_s'] >= 1. and events['nonsole_landing_observed']),
            'recording_is_a_successful_bend':bool(trial['motion_verdict']['passed']),
            'proxy_quality_checks':quality_checks,'within_prior_proxy_budgets':all(quality_checks.values()),
            'human_fall_realism_validated':False,'approved_as_training_data':False}
