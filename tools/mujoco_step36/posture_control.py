"""One bounded posture-servo profile on the UNCHANGED Step 35 physical model.

Only internal joints are actuated. The free root has no motor or servo term.
The proportional error is a geodesic quaternion/hinge error. Velocity feedback
is an affine native actuator bias, so MuJoCo's implicitfast integrator can
include its damping. Per-axis actuator output torque is clamped in MJCF.
Gains/limits are experimental engineering values, NOT human strength data.
"""
from __future__ import annotations
import math
import xml.etree.ElementTree as ET

PROFILE = 'dancemotion.bounded_internal_posture_servo.v1'
# kp [Nm/rad], kd [Nm*s/rad], output limit per axis [Nm].
GAINS = {
    'lumbar': (600., 40., 120.), 'thoracic': (600., 40., 120.),
    'neck': (80., 6., 25.), 'shoulder': (160., 12., 80.),
    'elbow': (100., 8., 50.), 'wrist': (35., 2., 15.),
    'hip': (800., 60., 250.), 'knee': (800., 45., 200.),
    'ankle': (500., 35., 120.), 'mtp': (60., 4., 25.),
}
# Frozen before native execution. These are engineering experiment criteria.
CRITERIA = {
    'duration_s': 4.0,
    'tail_window_s': 1.0,
    'fall_root_height_m': 0.55,
    'fall_tilt_deg': 60.,
    'root_height_loss_max_m': 0.10,
    'root_tilt_max_deg': 10.,
    'joint_rms_error_max_deg': 5.,
    'joint_max_error_max_deg': 15.,
    'joint_limit_excess_max_deg': 1.,
    'com_speed_rms_max_m_s': 0.05,
    'mean_floor_force_min_weight': 0.85,
    'mean_floor_force_max_weight': 1.15,
    'maximum_contact_penetration_m': 0.005,
    'foot_landmark_drift_max_m': 0.02,
    'maximum_tail_saturation_fraction': 0.05,
    'nonsole_force_threshold_N': 1.,
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def channels_for(profile):
    result = []
    for joint, spec in profile.items():
        kind = spec['type']
        require(kind in ('free', 'fixed', 'hinge', 'ball'), 'Unknown joint type')
        if kind in ('free', 'fixed'):
            continue
        group = joint.split('_', 1)[-1] if joint.startswith(('left_', 'right_')) else joint
        require(group in GAINS, 'Missing actuator specification for '+joint)
        kp, kd, limit = GAINS[group]
        for axis in range(3 if kind == 'ball' else 1):
            gear = [0.]*6
            gear[axis] = 1.
            result.append({'name': f'torque_{joint}_{axis}', 'joint': joint,
                'axis': axis, 'kind': kind, 'gear': gear, 'kp_Nm_per_rad': kp,
                'kd_Nm_s_per_rad': kd, 'limit_Nm': limit})
    require(len({x['name'] for x in result}) == len(result), 'Duplicate actuator name')
    return result


def structural_tree(node):
    return (node.tag, tuple(sorted(node.attrib.items())),
            tuple(structural_tree(x) for x in node))


def assert_only_actuation_added(base_xml, actuated_xml, channels):
    before, after = ET.fromstring(base_xml), ET.fromstring(actuated_xml)
    actuator = after.find('actuator')
    require(actuator is not None and len(actuator) == len(channels), 'Actuator set differs')
    after.remove(actuator)
    require(after.attrib.get('model') == 'DanceMotion_posture_probe_v1', 'Unexpected model name')
    after.attrib['model'] = before.attrib['model']
    custom = after.find('custom')
    added = [x for x in custom if x.attrib.get('name') == 'actuation_profile']
    require(len(added) == 1 and added[0].attrib.get('data') == PROFILE, 'Missing actuator profile')
    custom.remove(added[0])
    old_scope = before.find("custom/text[@name='scope']")
    custom.find("text[@name='scope']").attrib['data'] = old_scope.attrib['data']
    require(structural_tree(after) == structural_tree(before),
            'Actuation change modified the mechanical model, contacts, inertia, or integration settings')


def make_actuated_xml(base_xml, channels):
    root = ET.fromstring(base_xml)
    require(root.tag == 'mujoco' and root.find('actuator') is None,
            'Expected the unpowered accepted model')
    require(root.find('equality') is None and root.find('tendon') is None,
            'Unexpected support/tendon in accepted model')
    root.attrib['model'] = 'DanceMotion_posture_probe_v1'
    root.find("custom/text[@name='scope']").attrib['data'] = (
        'ENGINEERING MANNEQUIN. Same Step 35 mechanics; bounded internal torque servos. '
        'Free pelvis; no external support. Not human biomechanics or guaranteed balance.')
    ET.SubElement(root.find('custom'), 'text', name='actuation_profile', data=PROFILE)
    actuator = ET.SubElement(root, 'actuator')
    for ch in channels:
        require(ch['kind'] in ('hinge', 'ball'), 'Free/fixed frame cannot be actuated')
        require(ch['joint'] != 'pelvis', 'Root actuation forbidden')
        limit, kd = ch['limit_Nm'], ch['kd_Nm_s_per_rad']
        require(all(math.isfinite(x) and x > 0 for x in (limit, kd, ch['kp_Nm_per_rad'])),
                'Invalid controller parameter')
        # Torque = clamp(ctrl - kd * actuator_velocity, +/- limit).
        # The controller supplies ctrl = kp * geodesic_error + internal bias torque.
        ET.SubElement(actuator, 'general', name=ch['name'], joint='joint_'+ch['joint'],
            gear=' '.join(format(x, '.17g') for x in ch['gear']),
            dyntype='none', gaintype='fixed', gainprm='1', biastype='affine',
            biasprm=f'0 0 {-kd:.17g}', ctrllimited='false',
            forcelimited='true', forcerange=f'{-limit:.17g} {limit:.17g}')
    ET.indent(root, space='  ')
    xml = ET.tostring(root, encoding='unicode')+'\n'
    assert_only_actuation_added(base_xml, xml, channels)
    return xml


def expected_torque(command, velocity, channel):
    require(math.isfinite(command) and math.isfinite(velocity), 'Nonfinite motor input')
    raw = command-channel['kd_Nm_s_per_rad']*velocity
    limit = channel['limit_Nm']
    return min(limit, max(-limit, raw)), abs(raw) >= limit


def apply_controller(mj, np, model, data, target, bindings):
    """Set only controls; never assign pose, velocity, time, or applied forces."""
    error = np.empty(model.nv)
    mj.mj_differentiatePos(model, error, 1.0, data.qpos, target)
    require(np.all(np.isfinite(error)), 'Nonfinite posture error')
    for ch in bindings:
        # Model-based feedforward on INTERNAL axes only. No free-root compensation.
        data.ctrl[ch['actuator_id']] = (
            ch['kp_Nm_per_rad']*error[ch['dof_address']] + data.qfrc_bias[ch['dof_address']])
    require(np.all(np.isfinite(data.ctrl)), 'Nonfinite torque command')
    return error


def joint_error_metrics(error, bindings):
    norms = {}
    for ch in bindings:
        e = float(error[ch['dof_address']])
        require(math.isfinite(e), 'Nonfinite joint error')
        norms[ch['joint']] = norms.get(ch['joint'], 0.)+e*e
    values = [math.sqrt(v) for v in norms.values()]
    require(bool(values), 'No internal joint errors')
    return math.sqrt(sum(v*v for v in values)/len(values)), max(values)


def hold_verdict(summary, criteria=None):
    c = dict(CRITERIA if criteria is None else criteria)
    t = summary['tail']
    has_tail = t['samples'] > 0
    checks = {
        'complete_duration': summary['completed'] and summary['duration_s'] >= c['duration_s']-1e-8,
        'tail_available': t['samples'] > 0,
        'pelvis_height': has_tail and summary['initial_pelvis_z_m']-t['minimum_pelvis_z_m'] <= c['root_height_loss_max_m'],
        'pelvis_upright': has_tail and t['maximum_root_tilt_deg'] <= c['root_tilt_max_deg'],
        'joint_rms_tracking': has_tail and t['joint_rms_error_deg'] <= c['joint_rms_error_max_deg'],
        'joint_worst_tracking': has_tail and t['maximum_joint_error_deg'] <= c['joint_max_error_max_deg'],
        'joint_limit_excess': summary['maximum_limit_excess_deg'] <= c['joint_limit_excess_max_deg'],
        'quiet_com': has_tail and t['com_speed_rms_m_s'] <= c['com_speed_rms_max_m_s'],
        'floor_support': has_tail and c['mean_floor_force_min_weight'] <= t['mean_floor_force_N']/summary['weight_N'] <= c['mean_floor_force_max_weight'],
        'feet_only_support': summary['nonsole_support_samples'] == 0,
        'contact_budget': summary['minimum_contact_distance_m'] >= -c['maximum_contact_penetration_m'],
        'feet_not_sliding': summary['foot_landmark_drift_after_half_second_m'] <= c['foot_landmark_drift_max_m'],
        'limited_saturation': has_tail and t['saturation_fraction'] <= c['maximum_tail_saturation_fraction'],
    }
    return {'passed': all(checks.values()), 'checks': checks,
            'failed_checks': [name for name, passed in checks.items() if not passed],
            'meaning': 'Bounded four-second nominal posture hold under this engineering model; not general balance or human dance.'}
