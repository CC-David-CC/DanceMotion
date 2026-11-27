"""Step66 command-composition pilot on the accepted named-joint timeline.

Only upper-arm coordination changes. This module supplies desired references to
the existing BoundTimeline and support-aware controller; it never writes live
physical state or modifies an accepted recording.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math


DURATION_S = 14.0
RATES = (('1000hz', 0.001), ('2000hz', 0.0005))
KEYS = ('regression_left', 'synchronous_arms', 'cross_phase_arms')
LEG_JOINTS = tuple(side + '_' + joint for side in ('left', 'right')
                   for joint in ('hip', 'knee', 'ankle'))
TORSO_JOINTS = ('lumbar', 'thoracic')
ARM_JOINTS = ('left_shoulder', 'left_elbow', 'right_shoulder', 'right_elbow')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def value_digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def _accepted(prior):
    require(prior.get('schema') == 'dancemotion.support_aware_whole_body_experiment.v1',
            'Expected the accepted Step50 whole-body report')
    require(prior.get('motion_status') == 'BOUNDED_WHOLE_BODY_COORDINATION_ESTABLISHED'
            and prior.get('outcome', {}).get('passed') is True,
            'The source whole-body motion is not established')
    require(prior.get('inputs_unchanged') is True, 'The source report did not preserve its inputs')
    plans = prior['plan']['references']
    require(set(('whole_left', 'whole_right')) <= set(plans), 'Missing accepted whole-body references')
    wanted = set(LEG_JOINTS + TORSO_JOINTS + ARM_JOINTS)
    for name in ('whole_left', 'whole_right'):
        plan = plans[name]
        require(plan['schema'] == 'dancemotion.named_joint_timeline.v1'
                and plan['duration_s'] == DURATION_S and set(plan['tracks']) == wanted,
                'Unexpected accepted whole-body timeline shape')
    return plans


def _pulse(axis, start, rise_end, hold_end, finish, angle):
    """One complete target pulse in the existing timeline representation."""
    require(0.5 < start < rise_end < hold_end < finish < DURATION_S - 1,
            'A pulse must leave the original settling and final rest windows')
    return {
        'axis': copy.deepcopy(axis),
        'knots': [[0.0, 0.0], [float(start), 0.0], [float(rise_end), float(angle)],
                  [float(hold_end), float(angle)], [float(finish), 0.0], [DURATION_S, 0.0]],
        'active_window_s': [float(start), float(finish)],
        'holds': [{'window_s': [float(rise_end), float(hold_end)], 'angle_deg': float(angle)}],
    }


def _signed_level(track):
    values = [float(v) for _, v in track['knots']]
    nonzero = {v for v in values if v != 0.0}
    require(len(nonzero) == 1, 'Expected one signed nonzero arm target level')
    return nonzero.pop()


def references(prior):
    """Return three independent plan objects; prior input is never mutated."""
    accepted = _accepted(prior)
    regression = copy.deepcopy(accepted['whole_left'])
    synchronous = copy.deepcopy(regression)
    synchronous['name'] = 'synchronous_arms_whole_body'
    crossing = copy.deepcopy(regression)
    crossing['name'] = 'cross_phase_arms_whole_body'

    for side in ('left', 'right'):
        shoulder = side + '_shoulder'
        elbow = side + '_elbow'
        synchronous['tracks'][shoulder] = _pulse(
            regression['tracks'][shoulder]['axis'], 3, 5, 6, 8,
            _signed_level(regression['tracks'][shoulder]))
        synchronous['tracks'][elbow] = _pulse(
            regression['tracks'][elbow]['axis'], 1, 3, 8, 10,
            _signed_level(regression['tracks'][elbow]))

    # Elbow tracks remain exactly the original left-leading pair. Swapping the
    # shoulder timing while retaining each shoulder's original signed amplitude
    # changes inter-joint coordination; this is not a mirrored recorded motion.
    for side, other in (('left', 'right'), ('right', 'left')):
        name = side + '_shoulder'
        source = copy.deepcopy(regression['tracks'][other + '_shoulder'])
        source_peak = _signed_level(source)
        destination_peak = _signed_level(regression['tracks'][name])
        source['axis'] = copy.deepcopy(regression['tracks'][name]['axis'])
        ratio = destination_peak / source_peak
        source['knots'] = [[t, float(v) * ratio] for t, v in source['knots']]
        for hold in source['holds']:
            hold['angle_deg'] = float(hold['angle_deg']) * ratio
        crossing['tracks'][name] = source

    result = dict(zip(KEYS, (regression, synchronous, crossing)))
    verify_plan_preservation(prior, result)
    return result


def plan_trials():
    rows = []
    for key in KEYS:
        for suffix, dt in RATES:
            rows.append({
                'label': key + '_' + suffix,
                'reference': key,
                'group': 'regression' if key == 'regression_left' else 'candidate',
                'timestep_s': dt,
                'duration_s': DURATION_S,
                'baseline_label': 'whole_left_' + suffix if key == 'regression_left' else None,
                'reference_group': key,
                'split_assignment': 'unassigned',
            })
    return rows


def maximum_command_speed(track):
    """Analytic maximum for the accepted zero-endpoint-derivative quintic."""
    knots = track['knots']
    require(len(knots) >= 2, 'A timeline track needs at least two knots')
    speeds = []
    for (ta, va), (tb, vb) in zip(knots, knots[1:]):
        require(all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
                    for x in (ta, va, tb, vb)) and tb > ta,
                'A timeline track needs finite increasing knot times')
        speeds.append(1.875 * abs(vb - va) / (tb - ta))
    return max(speeds)


def verify_plan_preservation(prior, plans):
    accepted = _accepted(prior)
    baseline = accepted['whole_left']
    require(tuple(plans) == KEYS, 'Candidate reference coverage/order changed')
    require(plans['regression_left'] == baseline, 'Accepted whole-left regression changed')
    baseline_tracks = baseline['tracks']
    max_speeds = {}
    for key, plan in plans.items():
        require(plan['schema'] == baseline['schema'] and plan['duration_s'] == DURATION_S,
                'Reference schema or horizon changed')
        require(set(plan['tracks']) == set(baseline_tracks), 'A commanded joint was added or removed')
        for joint in LEG_JOINTS + TORSO_JOINTS:
            require(plan['tracks'][joint] == baseline_tracks[joint],
                    'Accepted leg/torso track changed: ' + key + ':' + joint)
        speed = {}
        for joint, track in plan['tracks'].items():
            old = baseline_tracks[joint]
            require(track['axis'] == old['axis'], 'Command axis changed: ' + key + ':' + joint)
            require({float(v) for _, v in track['knots']} == {float(v) for _, v in old['knots']},
                    'Signed amplitude set changed: ' + key + ':' + joint)
            speed[joint] = maximum_command_speed(track)
            require(speed[joint] <= maximum_command_speed(old) + 1e-12,
                    'Command speed envelope expanded: ' + key + ':' + joint)
        max_speeds[key] = speed
    for key in KEYS[1:]:
        for old_name in ('whole_left', 'whole_right'):
            require(plans[key]['tracks'] != accepted[old_name]['tracks'],
                    'A candidate is an unchanged preceding schedule')
    require(plans[KEYS[1]]['tracks'] != plans[KEYS[2]]['tracks'], 'Candidate schedules duplicate one another')
    return {
        'status': 'STEP66_COMMAND_PLAN_INVARIANTS_VERIFIED',
        'reference_plan_sha256': {key: value_digest(plan) for key, plan in plans.items()},
        'parent_reference_plan_sha256': {key: value_digest(accepted[key]) for key in ('whole_left', 'whole_right')},
        'leg_tracks_preserved': list(LEG_JOINTS),
        'torso_tracks_preserved': list(TORSO_JOINTS),
        'only_commanded_arm_coordination_changed': True,
        'axes_and_signed_amplitudes_preserved': True,
        'maximum_command_speed_deg_s': max_speeds,
        'duration_s': DURATION_S,
        'trial_count': len(plan_trials()),
        'maximum_integration_steps': sum(round(row['duration_s'] / row['timestep_s']) for row in plan_trials()),
        'split_assignment': 'unassigned',
        'scope': 'Desired commands only; every native physical trial and its motion gates still must execute.',
    }


def bind_all(runtime, mapping, nq, neutral, prior):
    plans = references(prior)
    return {key: runtime.jt.BoundTimeline(
        runtime.rig, runtime.profile, mapping, runtime.pp, nq, neutral, plan,
        anchor_frames=runtime.lr.ANCHORS)
        for key, plan in plans.items()}


def audit_bound_references(runtime, refs, prior):
    """Check actual existing BoundTimeline outputs without native integration."""
    plans = references(prior)
    result = verify_plan_preservation(prior, plans)
    require(tuple(refs) == KEYS, 'Bound candidate reference inventory changed')
    baselines = [row for row in prior['trials']
                 if row['label'] in ('whole_left_1000hz', 'whole_left_2000hz')]
    require(len(baselines) == 2, 'Accepted paired whole-left baselines missing')
    reference_spec = refs['regression_left'].specification()
    for row in baselines:
        require(row['completed'] and row['motion_verdict']['passed'], 'Unqualified whole-left baseline')
        require(reference_spec == row['reference'], 'Accepted bound whole-left descriptor changed')
    old_root = reference_spec['root_placement']
    maxima = {'root_translation_m': 0.0, 'leg_local_rotation_component': 0.0,
              'torso_local_rotation_component': 0.0, 'foot_anchor_m': 0.0}
    for key, ref in refs.items():
        spec = ref.specification()
        require(spec['timeline'] == plans[key], 'BoundTimeline changed a command plan')
        require(spec['root_placement'] == old_root, 'Reference root-placement contract changed')
        require(spec['recovery_window_s'] == [13.0, 14.0], 'Final recovery window changed')
        require(set(spec['moving_joints']) == set(reference_spec['moving_joints']), 'Commanded joints changed')
        for joint, speed in spec['maximum_command_speed_deg_s'].items():
            require(abs(speed - result['maximum_command_speed_deg_s'][key][joint]) <= 1e-12,
                    'Independent command-speed calculation disagrees with BoundTimeline')
        for index in range(1401):
            t = index / 100.0
            person = ref.person_at(t)
            baseline = refs['regression_left'].person_at(t)
            maxima['root_translation_m'] = max(maxima['root_translation_m'],
                math.dist(person['root_position'], baseline['root_position']))
            for joint in LEG_JOINTS + TORSO_JOINTS:
                field = 'leg_local_rotation_component' if joint in LEG_JOINTS else 'torso_local_rotation_component'
                maxima[field] = max(maxima[field], *(abs(a-b) for a,b in zip(
                    person['local_rotations'][joint], baseline['local_rotations'][joint])))
            xyz, _ = runtime.rig.forward(person['local_rotations'], person['root_position'])
            for joint, wanted in old_root['initial_frame_anchors_m'].items():
                maxima['foot_anchor_m'] = max(maxima['foot_anchor_m'], math.dist(xyz[joint], wanted))
        require(ref.person_at(12.0) == ref.person_at(14.0), 'A candidate lacks the unchanged neutral final tail')
    require(all(value < 1e-9 for value in maxima.values()), 'Candidate fixed-stance target invariants failed')
    result['bound_reference_checks'] = {
        'timestamps_per_reference': 1401, 'references_checked': len(refs),
        'maxima': maxima, 'physical_root_commanded': False,
        'native_steps': 0,
    }
    return result
