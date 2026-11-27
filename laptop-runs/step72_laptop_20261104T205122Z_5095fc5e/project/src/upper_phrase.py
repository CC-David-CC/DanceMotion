"""Compile an eight-second upper-body phrase to ordinary canonical scene samples.

The existing four-second planted-foot clip repeats twice. Six upper-body joints
are controlled independently of that unchanged root/lower-body trajectory. This
is prescribed kinematics, not a dynamics solver or a learned choreography model.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import itertools
import math
from pathlib import Path

from kinematics import IDENTITY, make_dancer, multiply
from make_releve_sequence import build_clip as build_releve, smoothstep5
from scene_contract import require_name
from surface_geometry import body_capsules

MODEL = 'procedural_upper_phrase.v1'
FPS, FRAME_COUNT = 24, 192
ARRANGEMENTS = ('unison', 'staggered', 'varied')
UPPER_JOINTS = ('lumbar', 'thoracic', 'left_shoulder', 'right_shoulder',
                'left_elbow', 'right_elbow')
# u, shoulder lift, forward sweep, elbow bend, torso turn, thoracic side bend.
# Authoring controls in degrees, NOT clinically defined anatomical angles.
# Bend the elbows before raising the arms to stay within the fixed stage slots.
KEY_POSES = (
    (0.000, 0., 0., 0., 0., 0.),
    (0.125, 0., 0., 65., 0., 0.),
    (0.250, 65., 0., 70., 0., 0.),
    (0.375, 65., 25., 80., 18., 0.),
    (0.500, 70., 25., 80., -18., 0.),
    (0.625, 105., 0., 50., 0., 0.),
    (0.750, 35., 10., 75., 0., 4.),
    (0.875, 0., 0., 65., 0., 0.),
    (1.000, 0., 0., 0., 0., 0.),
)
ACTIVE_START, ACTIVE_INTERVALS = 8, 160
AMPLITUDES = (1., .85, .95, .80, .90)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def finite(value, label):
    require(type(value) in (int, float) and math.isfinite(value),
            f'{label} must be a finite number, not a boolean')
    return float(value)


def axis_quaternion(axis, degrees):
    """Active parent-relative rotation; existing (w,x,y,z) convention."""
    require(isinstance(axis, (tuple, list)) and len(axis) == 3, 'Axis needs three components')
    axis = tuple(finite(x, 'axis') for x in axis)
    length = math.hypot(*axis)
    require(length > 1e-12, 'Rotation axis must be nonzero')
    half = math.radians(finite(degrees, 'angle')) / 2
    return (math.cos(half), *(math.sin(half)*x/length for x in axis))


def controls(sample, delay_samples=0, amplitude=1., turn_sign=1):
    """C2 scalar interpolation with rest holds before and after the phrase."""
    sample = finite(sample, 'sample')
    require(type(delay_samples) is int and 0 <= delay_samples <= 16, 'Invalid start delay')
    amplitude = finite(amplitude, 'amplitude')
    require(.8 <= amplitude <= 1., 'Amplitude outside the bounded phrase range')
    require(type(turn_sign) is int and turn_sign in (-1, 1), 'Turn sign must be -1 or 1')
    u = (sample - ACTIVE_START - delay_samples) / ACTIVE_INTERVALS
    values = KEY_POSES[0][1:]
    if 0. < u < 1.:
        a, b = next((a, b) for a, b in zip(KEY_POSES, KEY_POSES[1:]) if a[0] <= u <= b[0])
        w = smoothstep5((u-a[0])/(b[0]-a[0]))
        values = tuple(x+(y-x)*w for x, y in zip(a[1:], b[1:]))
    lift, sweep, elbow, turn, bend = (v*amplitude for v in values)
    return lift, sweep, elbow, turn*turn_sign, bend*turn_sign


def upper_rotations(sample, delay_samples=0, amplitude=1., turn_sign=1):
    lift, sweep, elbow, turn, bend = controls(sample, delay_samples, amplitude, turn_sign)
    result = {'lumbar': axis_quaternion((0,0,1), .6*turn),
              'thoracic': multiply(axis_quaternion((0,0,1), .4*turn),
                                   axis_quaternion((0,1,0), bend))}
    for side, sign in (('left', -1), ('right', 1)):
        result[side+'_shoulder'] = multiply(axis_quaternion((0,0,1), sign*sweep),
                                           axis_quaternion((0,1,0), -sign*lift))
        # Perpendicular to the prototype's diagonal rest forearm; positive
        # rotation bends toward local +Y before the parent's transform applies.
        result[side+'_elbow'] = axis_quaternion((1,0,sign), elbow)
    return {name: list(q) for name, q in result.items()}


def motion_spec(count=10, arrangement='varied'):
    from box_stage import SLOTS
    require(type(count) is int and 1 <= count <= 10, 'Dancer count must be an integer from 1 through 10')
    require(arrangement in ARRANGEMENTS, 'Arrangement must be unison, staggered or varied')
    instances = []
    for i in range(count):
        instances.append({'id': f'dancer_{i+1:03d}', 'slot_xy_m': list(SLOTS[i]),
            'template_index': 0 if arrangement == 'unison' else i % 3,
            'upper_delay_samples': 0 if arrangement == 'unison' else (i % 3)*8,
            'upper_amplitude': AMPLITUDES[i % 5] if arrangement == 'varied' else 1.,
            'turn_sign': -1 if arrangement == 'varied' and i % 2 else 1})
    return {'model': MODEL, 'arrangement': arrangement,
        'provenance': 'Authored procedural kinematics; no human recordings, pose weights or learned model',
        'timing': {'fps': FPS, 'samples': FRAME_COUNT, 'active_start_sample': ACTIVE_START,
            'active_intervals': ACTIVE_INTERVALS, 'lower_period_samples': 96, 'lower_repetitions': 2},
        'upper_curve': {'columns': ['u', 'shoulder_lift_deg', 'forward_sweep_deg', 'elbow_bend_deg',
                                   'torso_turn_deg', 'thoracic_side_bend_deg'],
            'poses': [list(p) for p in KEY_POSES],
            'interpolation': 'quintic smoothstep per scalar; C2 joins, not continuous jerk'},
        'instances': instances}


def validate_motion(motion):
    from box_stage import digest
    require(isinstance(motion, dict), 'Motion must be an object')
    instances = motion.get('instances')
    require(isinstance(instances, list), 'Motion instances must be a list')
    expected = motion_spec(len(instances), motion.get('arrangement'))
    # Named finite arrangements, not arbitrary edited choreography acceptance.
    require(digest(motion) == digest(expected), 'Upper phrase recipe differs from its declared arrangement')
    return motion


def compile_frames(motion):
    validate_motion(motion)
    base = build_releve()
    require(base['fps'] == FPS and len(base['frames']) == 96, 'Inherited lower-body timing changed')
    first = base['frames'][0]['people']
    frames = []
    for sample in range(FRAME_COUNT):
        people = []
        for inst in motion['instances']:
            index = inst['template_index']
            p = copy.deepcopy(base['frames'][sample % 96]['people'][index])
            require(not (set(p['local_rotations']) & set(UPPER_JOINTS)), 'Motion joint ownership conflicts')
            p['id'] = inst['id']
            p['root_position'][0] += inst['slot_xy_m'][0] - first[index]['root_position'][0]
            p['root_position'][1] += inst['slot_xy_m'][1]
            p['local_rotations'].update(upper_rotations(sample, inst['upper_delay_samples'],
                                                       inst['upper_amplitude'], inst['turn_sign']))
            # Retained intent_label describes the FOOT state, not a whole-body
            # action category and not an observer input.
            people.append(p)
        frames.append({'frame': sample+1, 'people': people})
    return frames


def build_clip(count=10, arrangement='varied', lighting='single_small'):
    from box_stage import stage_spec
    motion = motion_spec(count, arrangement)
    return {'schema': 'dancemotion.scene.v1', 'fps': FPS, 'stage': stage_spec(lighting),
            'motion': motion, 'frames': compile_frames(motion)}


def _dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def _sub(a, b):
    return tuple(x-y for x, y in zip(a, b))


def point_segment_distance(p, a, b):
    v = _sub(b, a); length2 = _dot(v, v)
    t = max(0., min(1., _dot(_sub(p, a), v)/length2)) if length2 else 0.
    return math.dist(p, tuple(x+t*y for x, y in zip(a, v)))


def segment_distance(p, q, r, s):
    """Closed segment distance: interior quadratic minimum or boundary projections."""
    candidates = [point_segment_distance(p,r,s), point_segment_distance(q,r,s),
                  point_segment_distance(r,p,q), point_segment_distance(s,p,q)]
    u, v, w = _sub(q,p), _sub(s,r), _sub(p,r)
    a, b, c = _dot(u,u), _dot(u,v), _dot(v,v)
    d, e = _dot(u,w), _dot(v,w)
    det = a*c-b*b
    if det > 1e-14*a*c:
        x, y = (b*e-c*d)/det, (a*e-b*d)/det
        if 0. <= x <= 1. and 0. <= y <= 1.:
            candidates.append(math.dist(tuple(p[i]+x*u[i] for i in range(3)),
                                        tuple(r[i]+y*v[i] for i in range(3))))
    return min(candidates)


def arm_clearance_pairs(capsules):
    """Arms vs trunk/head and opposite arm; not full-body collision certification.

    Connected same-arm links and collarbone attachments are not collision pairs.
    The exact scope is returned in the report's pair count and documented here.
    """
    arms = {side: [c for c in capsules
        if c.start in {side+'_'+p for p in ('shoulder','elbow','wrist','palm')}
        and c.end.startswith(side+'_')] for side in ('left','right')}
    core = [c for c in capsules if not any(c.start.startswith(s+'_') or c.end.startswith(s+'_')
                                          for s in ('left','right'))]
    return ([(a,b) for side in arms for a in arms[side] for b in core]
            + list(itertools.product(arms['left'],arms['right'])))


def arm_clearance(positions, pairs):
    """Minimum scoped capsule clearance, with conservative bounds for pruning.

    AABB distance is a lower bound on segment distance. Bounds only skip a pair
    when it cannot improve the current exact minimum; no threshold is relaxed.
    """
    bounds = {}
    for pair in pairs:
        for c in pair:
            if c.name not in bounds:
                a, b = positions[c.start], positions[c.end]
                bounds[c.name] = (tuple(min(x,y) for x,y in zip(a,b)),
                                  tuple(max(x,y) for x,y in zip(a,b)))
    best = (math.inf, '', '')
    for a, b in pairs:
        lo1, hi1 = bounds[a.name]; lo2, hi2 = bounds[b.name]
        lower = math.hypot(*(max(0., lo1[i]-hi2[i], lo2[i]-hi1[i]) for i in range(3))) - a.radius-b.radius
        if lower > best[0] + 1e-12:
            continue
        distance = segment_distance(positions[a.start],positions[a.end],positions[b.start],positions[b.end])
        value = (distance-a.radius-b.radius, a.name, b.name)
        if value < best:
            best = value
    return best


def analyze_phrase(clip):
    """Sampled geometry diagnostics separate from deterministic recipe matching."""
    rig = make_dancer(); pairs = arm_clearance_pairs(body_capsules(rig))
    previous_pos, previous_q, first_pos = {}, {}, {}
    gap_min, bone_error, speed_max, angle_max = math.inf, 0., 0., 0.
    wrist_motion, turn_span, height_range = {}, {}, {}
    states = 0
    for frame in clip['frames']:
        for person in frame['people']:
            pid = person['id']
            positions, _ = rig.forward(person['local_rotations'], person['root_position'])
            first_pos.setdefault(pid, positions)
            gap, a, b = arm_clearance(positions, pairs)
            require(gap >= .01, f"Arm clearance failed at frame {frame['frame']} {pid}: {a}/{b}, {gap:.6g} m")
            gap_min = min(gap_min, gap)
            for name, joint in rig.joints.items():
                if joint.parent is not None:
                    bone_error = max(bone_error, abs(math.dist(positions[name],positions[joint.parent])-math.hypot(*joint.offset)))
            require(bone_error < 1e-9, 'Bone length changed')
            if pid in previous_pos:
                speed_max = max(speed_max, *(math.dist(positions[j],previous_pos[pid][j])*FPS for j in positions))
                for j, q in person['local_rotations'].items():
                    before = previous_q[pid].get(j,IDENTITY)
                    cosine = min(1.,abs(_dot(q,before)/(math.hypot(*q)*math.hypot(*before))))
                    angle_max = max(angle_max,2*math.acos(cosine))
            previous_pos[pid],previous_q[pid] = positions,person['local_rotations']
            wrist_motion[pid] = max(wrist_motion.get(pid,0.),math.dist(positions['left_wrist'],first_pos[pid]['left_wrist']))
            v = _sub(positions['right_shoulder'],positions['left_shoulder'])
            angle = math.degrees(math.atan2(v[1],v[0])); lo,hi=turn_span.get(pid,(math.inf,-math.inf))
            turn_span[pid] = (min(lo,angle),max(hi,angle))
            height = positions['left_wrist'][2]-positions['left_shoulder'][2]
            lo,hi=height_range.get(pid,(math.inf,-math.inf));height_range[pid]=(min(lo,height),max(hi,height))
            states += 1
    require(speed_max < 4., 'Sampled joint speed exceeds this phrase contract')
    require(angle_max < .35, 'Sampled angular step exceeds this phrase contract')
    require(all(v>.5 for v in wrist_motion.values()), 'Insufficient wrist movement')
    require(all(hi-lo>25. for lo,hi in turn_span.values()), 'Both torso-turn directions not demonstrated')
    require(all(hi>.1 for lo,hi in height_range.values()), 'Wrists never rise above shoulders')
    loop_error = max(math.dist(previous_pos[pid][name],points[name]) for pid,points in first_pos.items() for name in points)
    require(loop_error < 1e-9, 'Start and end poses differ at the loop boundary')
    return {'status':'UPPER_PHRASE_SAMPLED_GEOMETRY_VERIFIED','states_checked':states,
        'arm_clearance_pairs_per_state':len(pairs),
        'minimum_arm_core_or_opposite_arm_capsule_gap_m':gap_min,
        'maximum_bone_length_error_m':bone_error,'maximum_sampled_joint_speed_m_s':speed_max,
        'maximum_sampled_rotation_step_rad':angle_max,'maximum_end_to_start_joint_error_m':loop_error,
        'maximum_left_wrist_displacement_m_by_person':wrist_motion,
        'shoulder_axis_yaw_range_deg_by_person':turn_span,
        'left_wrist_height_relative_to_shoulder_m_by_person':height_range,
        'limitations':['Sampled capsule checks, not full-body/mesh or continuous-time collision certification',
          'Bounds are engineering limits of this fixture, not anatomical or biomechanical limits',
          'Two inherited foot-motion cycles and one authored upper phrase; no locomotion',
          'No balance, support forces, human-data transfer, learning or observer assessment']}


def main():
    from box_stage import analyze_clip, digest, output_path, publish_json
    from stage_lighting import PRESETS
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--people',type=int,default=10)
    parser.add_argument('--arrangement',choices=ARRANGEMENTS,default='varied')
    parser.add_argument('--lighting',choices=PRESETS,default='single_small')
    parser.add_argument('--output-name',default='phrase_step33')
    args=parser.parse_args();name=require_name(args.output_name,'Output name')
    source=output_path(Path('data')/(name+'.json'))
    report_path=output_path(Path('data')/(name+'_math_report.json'))
    require(not source.exists() and not report_path.exists(),'Output exists; use a new --output-name')
    print('UPPER_PHRASE_COMPILE',flush=True)
    clip=build_clip(args.people,args.arrangement,args.lighting)
    print('UPPER_PHRASE_GEOMETRY_CHECK',flush=True);report=analyze_clip(clip)
    publish_json(source,clip);report['source_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
    publish_json(report_path,report)
    print('UPPER_PHRASE_SOURCE_VERIFIED',flush=True)
    print(f'People: {args.people} | Samples: {FRAME_COUNT} | FPS: {FPS} | Arrangement: {args.arrangement}')
    print('Fixed capture-rig SHA256:',report['capture_rig_sha256'])
    print('Lighting:',args.lighting,'| SHA256:',digest(clip['stage']['lighting']))
    print('Minimum camera margins:',report['minimum_normalized_camera_margin'])
    print('Maximum material-anchor drift (m):',report['maximum_material_anchor_drift_m'])
    print('Minimum actor-box gap (m):',report['minimum_actor_box_gap_m'])
    print('Source:',source);print('Math report:',report_path)
    print('Prescribed kinematics only. Native export, GUI playback and visual acceptance are separate.')


if __name__ == '__main__':main()
