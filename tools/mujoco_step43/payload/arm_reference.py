"""A bounded desired-pose curve, not simulated motion or a new body model.

Time is the only runtime input. Root/lower-body targets stay at the original
neutral pose. The controller receives positions only; its existing velocity
feedback and force law remain unchanged (no velocity/acceleration feedforward).
"""
from __future__ import annotations
import copy
import math

SCHEMA = 'dancemotion.scheduled_arm_reference.v3'
SIDES = ('left', 'right')
# t [s], shoulder lateral lift [deg], elbow flexion [deg].
KNOTS = ((0., 0., 0.), (1., 0., 0.), (3., 0., 30.),
         (5., 20., 30.), (6., 20., 30.), (8., 0., 30.),
         (10., 0., 0.), (12., 0., 0.))
DURATION = 12.
MOVING_JOINTS = ('left_shoulder', 'left_elbow', 'right_shoulder', 'right_elbow')


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def checked_sides(sides=SIDES) -> tuple[str, ...]:
    """One nonempty selection of canonical arm names, never a gain or lock mode."""
    require(isinstance(sides, (tuple, list)) and 1 <= len(sides) <= 2,
            'Expected one or both arm sides')
    require(all(isinstance(s, str) and s in SIDES for s in sides)
            and len(set(sides)) == len(sides), 'Unknown or duplicate arm side')
    return tuple(s for s in SIDES if s in sides)


def checked_offsets(sides=SIDES, start_offsets_s=None) -> dict[str, float]:
    """Independent arm clocks; absent offsets mean the ordinary zero-offset recipe.

    Participation and timing have one normalized representation: one nonnegative
    start offset per selected arm. No live engine state is visible here.
    """
    selected = checked_sides(sides)
    offsets = {side: 0. for side in selected} if start_offsets_s is None else start_offsets_s
    require(isinstance(offsets, dict) and set(offsets) == set(selected),
            'Start offsets must cover exactly the selected arms')
    require(all(isinstance(v, (int, float)) and not isinstance(v, bool)
                and math.isfinite(v) and 0. <= v <= 60. for v in offsets.values()),
            'Start offset outside bounded 0..60 second reference domain')
    return {side: float(offsets[side]) for side in selected}


def moving_joints(sides=SIDES) -> tuple[str, ...]:
    return tuple(s+'_'+part for s in checked_sides(sides) for part in ('shoulder', 'elbow'))


def held_arm_joints(sides=SIDES) -> tuple[str, ...]:
    selected = checked_sides(sides)
    return tuple(s+'_'+part for s in SIDES if s not in selected
                 for part in ('shoulder', 'elbow', 'wrist'))


def smooth5(u: float) -> float:
    require(math.isfinite(u) and 0. <= u <= 1., 'Smoothstep coordinate outside [0,1]')
    return u*u*u*(10.+u*(-15.+6.*u))


def angles(time_seconds: float) -> tuple[float, float]:
    require(isinstance(time_seconds, (int, float)) and not isinstance(time_seconds, bool)
            and math.isfinite(time_seconds) and time_seconds >= 0., 'Invalid reference time')
    if time_seconds >= DURATION:
        return 0., 0.
    a, b = next((a, b) for a, b in zip(KNOTS, KNOTS[1:]) if a[0] <= time_seconds <= b[0])
    w = smooth5((time_seconds-a[0])/(b[0]-a[0]))
    return tuple(a[i]+(b[i]-a[i])*w for i in (1, 2))


def axis_quaternion(axis: tuple[float, float, float], degrees: float) -> list[float]:
    norm = math.hypot(*axis)
    require(norm > 0 and math.isfinite(norm) and math.isfinite(degrees), 'Invalid rotation')
    a = math.radians(degrees)*.5
    return [math.cos(a), *(math.sin(a)*x/norm for x in axis)]


def person_at(neutral: dict, time_seconds: float, sides=SIDES, *, start_offsets_s=None) -> dict:
    offsets = checked_offsets(sides, start_offsets_s)
    require(isinstance(time_seconds, (int, float)) and not isinstance(time_seconds, bool)
            and math.isfinite(time_seconds) and time_seconds >= 0., 'Invalid reference time')
    p = copy.deepcopy(neutral)
    for side, offset in offsets.items():
        lift, bend = angles(max(0., time_seconds - offset))
        sign = -1 if side == 'left' else 1
        # Same canonical axes as upper_phrase.py, with no sweep or torso turn.
        p['local_rotations'][side+'_shoulder'] = axis_quaternion((0., 1., 0.), -sign*lift)
        p['local_rotations'][side+'_elbow'] = axis_quaternion((1., 0., sign), bend)
    return p


def specification(sides=SIDES, *, start_offsets_s=None) -> dict:
    offsets = checked_offsets(sides, start_offsets_s)
    selected = tuple(offsets)
    duration = DURATION + max(offsets.values())
    moving = moving_joints(selected)
    active = {j: [offsets[j.split('_', 1)[0]] + 1., offsets[j.split('_', 1)[0]] + 10.] for j in moving}
    peak = {j: [offsets[j.split('_', 1)[0]] + 5., offsets[j.split('_', 1)[0]] + 6.] for j in moving}
    # Partition the trial at every arm's curve knot. RMS within each interval is
    # supplementary evidence; it prevents a short bad transition being averaged
    # into the much longer movement or its final rest. Initial 0.5 s is settling.
    joins = sorted({0., duration, *(offset+t for offset in offsets.values() for t,_,_ in KNOTS)})
    phases = [[max(.5, a), b] for a,b in zip(joins, joins[1:]) if b > max(.5, a)]
    return {'schema': SCHEMA, 'duration_s': duration,
            'columns': ['time_s', 'shoulder_lift_deg', 'elbow_flexion_deg'],
            'knots': [list(k) for k in KNOTS],
            'interpolation': 'quintic smoothstep, zero speed/acceleration at knot joins',
            'active_sides': list(selected), 'arm_start_offsets_s': offsets,
            'moving_joints': list(moving),
            'held_arm_joints': list(held_arm_joints(selected)),
            'active_window_s': [min(offsets.values())+1., max(offsets.values())+10.],
            'active_windows_s': active, 'peak_hold_windows_s': peak,
            'recovery_window_s': [duration-1., duration],
            'phase_windows_s': phases,
            'maximum_command_speed_deg_s': {'shoulder': 18.75, 'elbow': 28.125},
            'root_and_other_joint_targets': 'original neutral values; NOT physical constraints',
            'controller_change': 'none; position targets sampled on one continuous clock',
            'provenance': 'authored procedural reference, no human motion or learned policy'}


def validate_specification(spec: dict) -> dict:
    require(isinstance(spec, dict) and 'active_sides' in spec
            and 'arm_start_offsets_s' in spec, 'Missing scheduled reference specification')
    expected = specification(spec['active_sides'], start_offsets_s=spec['arm_start_offsets_s'])
    require(spec == expected, 'Reference specification differs from declared curve or schedule')
    return expected


class ArmReference:
    """Pure canonical-pose -> qpos adapter using the accepted named mapping."""
    def __init__(self, rig, profile: dict, mapping: dict, pp, nq: int, neutral: dict, sides=SIDES, *, start_offsets_s=None):
        self._sides = checked_sides(sides)
        self._offsets = checked_offsets(self._sides, start_offsets_s)
        self.rig, self.pp, self.nq = rig, pp, nq
        self.profile, self.mapping = copy.deepcopy(profile), copy.deepcopy(mapping)
        self.neutral = copy.deepcopy(neutral)
        for side in ('left', 'right'):
            require(profile[side+'_shoulder']['type'] == 'ball'
                    and profile[side+'_elbow']['type'] == 'hinge', 'Unexpected arm model')
            sign = -1 if side == 'left' else 1
            expected = [1/math.sqrt(2), 0., sign/math.sqrt(2)]
            require(max(abs(a-b) for a,b in zip(profile[side+'_elbow']['axis'],expected)) < 1e-12,
                    'Canonical elbow axis changed')
        self(0.)  # Validate the complete neutral representation without mutating inputs.

    @property
    def sides(self):
        return self._sides

    def specification(self):
        return specification(self._sides, start_offsets_s=self._offsets)

    def person_at(self, time_seconds: float):
        return person_at(self.neutral, time_seconds, self._sides, start_offsets_s=self._offsets)

    def __call__(self, time_seconds: float):
        return self.pp.encode_qpos(self.rig, self.person_at(time_seconds),
                                   self.mapping, self.profile, self.nq)


def reference_geometry(neutral, rig, profile, pp, geoms, upper, surface, policy, sides=SIDES, *, start_offsets_s=None) -> dict:
    """100 Hz sampled reference checks; not continuous or dynamic certification."""
    caps = {c.name: c for c in surface.body_capsules(rig)}
    pairs = [(caps[a[8:]], caps[b[8:]]) for a,b in policy['enabled_pairs']
             if a.startswith('surface_') and b.startswith('surface_')]
    require(len(pairs) == 265, 'Changed reference capsule scope')
    start = rig.forward(neutral['local_rotations'], neutral['root_position'])
    lower = [n for n in rig.order if n.startswith(('left_', 'right_'))
             and n.split('_',1)[1] in ('hip','knee','ankle','hindfoot','midfoot','forefoot','mtp','toe')]
    spec = specification(sides, start_offsets_s=start_offsets_s)
    intervals = round(spec['duration_s'] * 100)
    require(abs(intervals/100. - spec['duration_s']) < 1e-9,
            'Sampled geometry requires an integral 100 Hz endpoint')
    minimum = math.inf; witness = None; max_lower = 0.; min_floor = math.inf
    for i in range(intervals+1):
        t = i/100.
        state = person_at(neutral, t, sides, start_offsets_s=start_offsets_s)
        positions, rotations = rig.forward(state['local_rotations'], state['root_position'])
        gap,a,b = upper.arm_clearance(positions, pairs)
        if gap < minimum:
            minimum, witness = gap, {'time_s':t, 'pair':[a,b]}
        max_lower = max(max_lower, *(math.dist(positions[n],start[0][n]) for n in lower))
        min_floor = min(min_floor, pp.proxy_minimum_z(geoms,positions,rotations))
    require(max_lower < 1e-12 and minimum >= -1e-9 and min_floor >= -1e-9,
            'Desired reference contains a lower-body change, ground penetration or enabled capsule overlap')
    return {'status':'SAMPLED_REFERENCE_GEOMETRY_CHECKED', 'samples':intervals+1, 'duration_s':spec['duration_s'],
            'arm_start_offsets_s':spec['arm_start_offsets_s'],
            'active_sides':list(checked_sides(sides)),
            'pairs_per_sample':len(pairs), 'minimum_enabled_capsule_gap_m':minimum,
            'worst_witness':witness, 'maximum_lower_joint_displacement_m':max_lower,
            'minimum_collision_surface_z_m':min_floor,
            'scope':'100 Hz desired poses; enabled capsule/sphere pairs and proxy floor height; not full mesh/dynamics'}
