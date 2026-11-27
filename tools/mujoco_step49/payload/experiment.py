#!/usr/bin/env python3
"""Qualify bounded internal actuation, then MEASURE a four-second posture hold.

Behavioral failures are outcomes, not hidden resets. No free-root motor,
external support, pose overwrite in integration, balancing planner or learning.
"""
from __future__ import annotations
import argparse
import copy
import gzip
import io
import json
import math
from pathlib import Path
import platform
import sys
import time
import traceback

sys.dont_write_bytecode = True
from bind_existing import bind, accepted_inputs, ordinary
from contact_observations import ContactObserver
from posture_control import (PROFILE, CRITERIA, channels_for, make_actuated_xml,
    expected_torque, apply_controller, joint_error_metrics, hold_verdict, require)


def check_version(mj, bridge):
    require(mj.__version__ == bridge.MUJOCO_VERSION and
            mj.mj_versionString() == bridge.MUJOCO_VERSION, 'Use the accepted MuJoCo 3.14.0 environment')


def bind_actuators(mj, np, model, base, rig, profile, mapping, channels):
    require(model.nu == len(channels) == 35 and model.na == 0,
            'Expected 35 stateless internal actuator channels')
    require(model.neq == 0 and model.nmocap == 0 and model.ntendon == 0,
            'Unexpected equality support, mocap body or tendon')
    require(np.all(model.body_gravcomp == 0), 'Body gravity compensation forbidden')
    require(model.nq == base.nq and model.nv == base.nv and model.nbody == base.nbody
            and model.ngeom == base.ngeom, 'Physical model dimensions changed')
    # Verify engine-compiled mechanics, not only the XML source transformation.
    for attr in ('body_mass', 'body_inertia', 'body_ipos', 'body_iquat', 'body_parentid',
                 'body_pos', 'body_quat', 'body_gravcomp', 'jnt_type', 'jnt_bodyid',
                 'jnt_qposadr', 'jnt_dofadr', 'jnt_pos', 'jnt_axis', 'jnt_range',
                 'jnt_limited', 'jnt_stiffness', 'dof_damping', 'dof_armature',
                 'dof_frictionloss', 'geom_type', 'geom_bodyid', 'geom_pos',
                 'geom_quat', 'geom_size', 'geom_contype', 'geom_conaffinity',
                 'geom_friction', 'geom_solref', 'geom_solimp', 'geom_margin', 'geom_gap'):
        require(np.array_equal(getattr(model, attr), getattr(base, attr)),
                'Compiled mechanics changed: '+attr)
    require(np.array_equal(model.opt.gravity, base.opt.gravity), 'Gravity changed')
    for attr in ('integrator', 'solver', 'cone', 'iterations', 'tolerance', 'disableflags', 'enableflags'):
        require(getattr(model.opt, attr) == getattr(base.opt, attr), 'Solver settings changed: '+attr)
    bindings, used = [], set()
    for ch in channels:
        name = ch['joint']
        jid = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, 'joint_'+name))
        aid = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_ACTUATOR, ch['name']))
        require(jid >= 0 and aid >= 0 and profile[name]['type'] in ('ball', 'hinge'), 'Missing internal channel')
        require(int(model.actuator_trntype[aid]) == int(mj.mjtTrn.mjTRN_JOINT)
                and int(model.actuator_trnid[aid, 0]) == jid, 'Wrong actuator transmission: '+ch['name'])
        require(np.array_equal(model.actuator_gear[aid], ch['gear']), 'Wrong gear: '+ch['name'])
        require(int(model.actuator_dyntype[aid]) == int(mj.mjtDyn.mjDYN_NONE)
                and int(model.actuator_gaintype[aid]) == int(mj.mjtGain.mjGAIN_FIXED)
                and int(model.actuator_biastype[aid]) == int(mj.mjtBias.mjBIAS_AFFINE), 'Wrong actuator law')
        require(float(model.actuator_gainprm[aid, 0]) == 1. and
                np.all(model.actuator_gainprm[aid, 1:] == 0), 'Wrong actuator gain')
        expected_bias = np.zeros(model.actuator_biasprm.shape[1])
        expected_bias[2] = -ch['kd_Nm_s_per_rad']
        require(np.array_equal(model.actuator_biasprm[aid], expected_bias), 'Wrong native velocity damping')
        require(bool(model.actuator_forcelimited[aid]) and
                np.array_equal(model.actuator_forcerange[aid], [-ch['limit_Nm'], ch['limit_Nm']]),
                'Actuator torque limit absent or changed')
        dof = int(model.jnt_dofadr[jid])+ch['axis']
        require(dof not in used, 'Duplicate controlled degree of freedom')
        used.add(dof)
        bindings.append(dict(ch, actuator_id=aid, dof_address=dof))
    root_jid = mapping[rig.root]['joint_id']
    root_dof = int(model.jnt_dofadr[root_jid])
    free = set(range(root_dof, root_dof+6))
    require(used.isdisjoint(free) and used | free == set(range(model.nv)),
            'Free root actuated or internal axis missing')
    return bindings, sorted(free)


def actuation_enabled(mj, model):
    """The compiled engine flag is the authority, not a second audit mode."""
    return not bool(int(model.opt.disableflags) & int(mj.mjtDisableBit.mjDSBL_ACTUATION))


def audit_motor_output(mj, np, model, data, bindings, root_dofs):
    """Audit one refreshed state under MuJoCo 3.14's actual actuation mode.

    With global actuation disabled, mj_fwdVelocity zeroes actuator_velocity;
    mj_fwdActuation zeroes actuator_force and qfrc_actuator. qvel still records
    moving joints. Those zeroed fields are NOT measurements of joint speed.
    Enabled unit-axis transmissions retain the original velocity/torque checks.
    This function reads but never repairs telemetry, physical state or flags.
    """
    enabled = actuation_enabled(mj, model)
    for field in ('qvel', 'ctrl', 'actuator_velocity', 'actuator_force',
                  'qfrc_actuator', 'qfrc_applied', 'xfrc_applied'):
        require(np.all(np.isfinite(getattr(data, field))), 'Nonfinite motor audit field: '+field)
    expected = np.zeros(model.nv)
    saturated = 0
    if enabled:
        for ch in bindings:
            aid, dof = ch['actuator_id'], ch['dof_address']
            actual_v, joint_v = float(data.actuator_velocity[aid]), float(data.qvel[dof])
            require(abs(actual_v-joint_v) < 1e-8,
                    f'Enabled actuator velocity mismatch: {ch["name"]}; '
                    f'actuator={actual_v:.17g}, joint={joint_v:.17g}, t={float(data.time):.17g}')
            torque, clip = expected_torque(float(data.ctrl[aid]), joint_v, ch)
            require(abs(float(data.actuator_force[aid])-torque) <= 1e-7*(1+abs(torque)),
                    'Native actuator output disagrees with bounded affine torque law: '+ch['name'])
            expected[dof] += torque
            saturated += int(clip)
        require(np.max(np.abs(data.qfrc_actuator-expected)) <= 1e-7,
                'Generalized actuator torque mapping mismatch')
    else:
        # These exact zeros are produced by the pinned engine's disabled path,
        # not relaxed tolerances or a silent skip of the passive-control audit.
        for field in ('actuator_velocity', 'actuator_force', 'qfrc_actuator'):
            require(np.all(getattr(data, field) == 0),
                    'Disabled actuation must zero '+field)
    require(np.max(np.abs(data.qfrc_actuator[root_dofs])) <= 1e-12, 'Free-root actuation detected')
    require(np.all(data.qfrc_applied == 0) and np.all(data.xfrc_applied == 0),
            'External force/support detected')
    return saturated


def native_actuation_modes_probe(mj, np, model, bindings, root_dofs):
    """Nonzero-velocity on/off/on probe; isolated data, no integration.

    A zero-velocity-only probe cannot expose the original false assertion.
    Mode switches restore the original model flag even if a check fails.
    """
    previous_flags = int(model.opt.disableflags)
    bit = int(mj.mjtDisableBit.mjDSBL_ACTUATION)
    checks, rejected = [], []
    data = mj.MjData(model)
    indices = [ch['dof_address'] for ch in bindings]
    aids = [ch['actuator_id'] for ch in bindings]
    try:
        for sign in (1., -1.):
            data.qvel[:] = sign*np.linspace(.05, .35, model.nv)
            data.ctrl[:] = sign*np.linspace(-.7, .9, model.nu)
            for enabled in (True, False, True):
                model.opt.disableflags = ((previous_flags & ~bit) if enabled else (previous_flags | bit))
                physical_before = (data.qpos.copy(), data.qvel.copy(), float(data.time), data.ctrl.copy())
                mj.mj_forward(model, data)
                require(np.array_equal(data.qpos, physical_before[0]) and
                        np.array_equal(data.qvel, physical_before[1]) and
                        float(data.time) == physical_before[2] and
                        np.array_equal(data.ctrl, physical_before[3]),
                        'Actuation-mode probe forward call changed supplied state or controls')
                audit_motor_output(mj, np, model, data, bindings, root_dofs)
                mismatch = float(np.max(np.abs(data.actuator_velocity[aids]-data.qvel[indices])))
                if not enabled:
                    require(mismatch > .01,
                            'Disabled regression did not exercise moving joints against zeroed telemetry')
                checks.append({'enabled': enabled, 'velocity_sign': sign,
                    'physical_joint_speed_max_rad_s': float(np.max(np.abs(data.qvel[indices]))),
                    'native_actuator_velocity_max_abs': float(np.max(np.abs(data.actuator_velocity))),
                    'native_joint_velocity_difference_max': mismatch,
                    'actuator_force_max_abs_Nm': float(np.max(np.abs(data.actuator_force))),
                    'qfrc_actuator_max_abs': float(np.max(np.abs(data.qfrc_actuator))),
                    'legacy_disabled_velocity_assertion_would_fail': (not enabled and mismatch >= 1e-8)})
                # Negative controls perturb only isolated diagnostic arrays;
                # telemetry must be rejected, not silently recomputed by audit.
                fields = ('actuator_velocity', 'actuator_force', 'qfrc_actuator',
                          'qfrc_applied', 'xfrc_applied')
                for field in fields:
                    value = getattr(data, field)
                    saved = value.copy()
                    flat = value.reshape(-1)
                    flat[0] += .01
                    caught = False
                    try:
                        audit_motor_output(mj, np, model, data, bindings, root_dofs)
                    except ValueError:
                        caught = True
                    finally:
                        value[:] = saved
                    require(caught, 'Motor audit accepted corrupted '+field)
                    rejected.append({'enabled': enabled, 'field': field, 'velocity_sign': sign})
                audit_motor_output(mj, np, model, data, bindings, root_dofs)
    finally:
        model.opt.disableflags = previous_flags
    require(int(model.opt.disableflags) == previous_flags, 'Actuation probe failed to restore engine options')
    print('MUJOCO_ACTUATION_MODES_VERIFIED cases=6 corrupted_telemetry_rejected=30', flush=True)
    return {'status': 'MUJOCO_ACTUATION_MODES_VERIFIED', 'cases': checks,
            'corruption_cases_rejected': rejected, 'model_flags_restored': True,
            'legacy_disabled_velocity_assertion_reproduced': True,
            'simulation_steps': 0,
            'meaning': 'Native refreshed telemetry under enabled/disabled/re-enabled actuation, not standing'}


def native_actuator_probe(mj, np, model, base, mapping, bindings, root_dofs,
                          rig, profile, geoms, clip, pp, ground, bridge, channels):
    data = mj.MjData(model)
    cases = 0
    max_geometry = 0.
    # Test at two different joint orientations, not just identity.
    for ordinal in (0, len(clip['frames'])//2):
        person = clip['frames'][ordinal]['people'][0]
        data.qpos[:] = pp.encode_qpos(rig, person, mapping, profile, model.nq)
        data.qvel[:] = 0.
        data.ctrl[:] = 0.
        mj.mj_forward(model, data)
        canonical = rig.forward(person['local_rotations'], person['root_position'])
        bridge.compare_world(canonical, bridge.read_world(data, mapping), 'Step36 actuator model pose')
        max_geometry = max(max_geometry, ground.compiled_geometry_audit(
            mj, np, model, data, geoms, canonical, bridge))
        for ch in bindings:
            for sign in (-1., 1.):
                data.ctrl[:] = 0.
                data.ctrl[ch['actuator_id']] = sign
                mj.mj_fwdActuation(model, data)
                audit_motor_output(mj, np, model, data, bindings, root_dofs)
                cases += 1
        data.qvel[:] = np.linspace(-0.15, 0.15, model.nv)
        for ch in bindings:
            data.ctrl[ch['actuator_id']] = (1 if ch['axis'] % 2 == 0 else -1)*4*ch['limit_Nm']
        mj.mj_forward(model, data)
        require(audit_motor_output(mj, np, model, data, bindings, root_dofs) == len(bindings),
                'Deliberate saturation was not clamped')
        cases += 1
        target = data.qpos.copy()
        # Deliberately give free-root target absurd translation; it must NOT affect commands.
        error = apply_controller(mj, np, model, data, target, bindings)
        baseline = data.ctrl.copy()
        root_address = mapping[rig.root]['qpos_address']
        target[root_address:root_address+3] += [10., -11., 12.]
        for name, entry in mapping.items():
            if entry['kind'] in ('free', 'ball'):
                a = entry['qpos_address']+(3 if entry['kind'] == 'free' else 0)
                target[a:a+4] *= -1
        changed = apply_controller(mj, np, model, data, target, bindings)
        require(np.max(np.abs(data.ctrl-baseline)) < 1e-8,
                'Commands depend on quaternion sign or a free-root target')
        cases += 1
    # A corrupted root transmission must fail binding before any experiment is allowed.
    victim = int(bindings[0]['actuator_id'])
    previous = int(model.actuator_trnid[victim, 0])
    model.actuator_trnid[victim, 0] = mapping[rig.root]['joint_id']
    rejected = False
    try:
        bind_actuators(mj, np, model, base, rig, profile, mapping, channels)
    except ValueError:
        rejected = True
    finally:
        model.actuator_trnid[victim, 0] = previous
    require(rejected, 'Deliberate free-root transmission was not rejected')
    modes = native_actuation_modes_probe(mj, np, model, bindings, root_dofs)
    print(f'MUJOCO_ACTUATION_VERIFIED channels={len(bindings)} cases={cases} root_motor_rejected=True', flush=True)
    return {'status': 'MUJOCO_ACTUATION_VERIFIED', 'channels': len(bindings),
            'native_cases': cases, 'free_root_motor_corruption_rejected': rejected,
            'maximum_compiled_geometry_support_error_m': max_geometry,
            'kinematics_and_mechanics_preserved': True, 'actuation_modes': modes}


def limit_excess_deg(data, mapping, profile):
    excess = 0.
    for name, spec in profile.items():
        a = mapping[name]['qpos_address']
        if spec['type'] == 'hinge':
            angle = float(data.qpos[a]); lo, hi = spec['range_rad']
            excess = max(excess, lo-angle, angle-hi)
        elif spec['type'] == 'ball':
            q = data.qpos[a:a+4]
            angle = 2*math.atan2(math.hypot(*(float(x) for x in q[1:])), abs(float(q[0])))
            excess = max(excess, angle-spec['range_rad'][1])
    return math.degrees(max(0., excess))


def foot_points(np, data, mapping):
    # Fixed MATERIAL points on the rear-foot and toe rigid bodies, not changing
    # contact minima or contact-list indices. Neutral sole samples are explicit.
    result = []
    for side in ('left', 'right'):
        for frame, local in ((side+'_ankle', (0., -.045, -.10)),
                             (side+'_mtp', (0., .05, -.04))):
            bid = mapping[frame]['body_id']
            p = data.xpos[bid]+np.asarray(data.xmat[bid]).reshape(3,3) @ np.asarray(local)
            result.append(p[:2].copy())
    return np.asarray(result)


def make_target_sampler(mj, np, model, target):
    """One target(t) boundary: freeze constant arrays, validate sampled arrays.

    A reference sees only time, never the live simulation state. This function
    returns independent arrays; it does not normalize, clamp or repair targets.
    Constant references use the identical numerical values as the old runner.
    """
    def checked(value):
        result = np.array(value, dtype=float, copy=True)
        require(result.shape == (model.nq,) and np.all(np.isfinite(result)),
                'Reference must contain nq finite positions')
        for jid in range(model.njnt):
            kind = int(model.jnt_type[jid])
            if kind in (int(mj.mjtJoint.mjJNT_FREE), int(mj.mjtJoint.mjJNT_BALL)):
                a = int(model.jnt_qposadr[jid]) + (3 if kind == int(mj.mjtJoint.mjJNT_FREE) else 0)
                require(abs(float(np.linalg.norm(result[a:a+4]))-1.) < 1e-9,
                        'Reference quaternion is not unit length')
        result.flags.writeable = False
        return result
    frozen = None if callable(target) else checked(target)
    def sample(time_seconds):
        require(math.isfinite(time_seconds) and time_seconds >= 0., 'Invalid reference time')
        return checked(target(time_seconds)) if frozen is None else frozen
    return sample


def run_trial(mj, np, model, mapping, rig, profile, pp, ground, bridge,
              bindings, root_dofs, initial, target, label, duration_s, enabled,
              out, check_fall=True, contact_observer=None, control_policy=None):
    """One initialization and one integration path for constant or timed targets."""
    require(isinstance(enabled, bool) and enabled == actuation_enabled(mj, model),
            'Trial actuation request differs from engine disableflags')
    command = apply_controller if control_policy is None else control_policy
    require(callable(command), 'Control policy must be callable')
    target_at = make_target_sampler(mj, np, model, target)
    data = mj.MjData(model)
    data.qpos[:] = pp.encode_qpos(rig, initial, mapping, profile, model.nq)
    data.qvel[:] = 0.
    mj.mj_forward(model, data)
    mj.mj_subtreeVel(model, data)
    root_body = mapping[rig.root]['body_id']
    initial_com = np.asarray(data.subtree_com[root_body]).copy()
    initial_com_v = np.asarray(data.subtree_linvel[root_body]).copy()
    initial_pelvis = float(data.xpos[root_body, 2])
    mass = float(np.sum(model.body_mass))
    h = float(model.opt.timestep); steps = round(duration_s/h)
    require(abs(h*steps-duration_s) < 1e-12 and steps > 0, 'Non-integral trial step count')
    floor_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, 'floor'))
    observer = contact_observer or ContactObserver(mj, np, model, floor_id)
    require(observer.model is model and observer.states == 0, 'Observer belongs to another model or trial')
    trace = out/(label+'.jsonl.gz')
    canonical_path = out/(label+'_canonical.jsonl.gz')
    tail = []
    floor_impulse = np.zeros(3)
    minimum_distance = 0.
    max_limit = max_torque = peak_floor = 0.
    foot_origin = None
    foot_drift = 0.
    nonsole = 0
    reason = None
    contact_samples = 0
    samples = canonical_samples = 0
    last_progress = -1
    print(f'STEP36_TRIAL {label} dt={h:g} duration={duration_s:g} powered={enabled}', flush=True)
    with (trace.open('xb') as raw, canonical_path.open('xb') as cr,
          gzip.GzipFile(fileobj=raw, mode='wb', filename='', mtime=0) as compressed,
          gzip.GzipFile(fileobj=cr, mode='wb', filename='', mtime=0) as cc):
        for step in range(steps+1):
            require(abs(float(data.time)-step*h) < 1e-8, 'Engine time jumped or reset')
            require(np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel)), 'Nonfinite physical state')
            warnings = {str(i): int(data.warning[i].number) for i in range(int(mj.mjtWarning.mjNWARNING))
                        if data.warning[i].number}
            require(not warnings, f'Engine warning in {label}: {warnings}')
            state_before = (data.qpos.copy(), data.qvel.copy(), float(data.time))
            current_target = target_at(step*h)
            error = command(mj, np, model, data, current_target, bindings)
            # Metrics are verified independently of the policy's return value.
            measured_error = np.empty(model.nv)
            mj.mj_differentiatePos(model, measured_error, 1., data.qpos, current_target)
            require(np.asarray(error).shape == (model.nv,) and np.all(np.isfinite(error))
                    and np.max(np.abs(np.asarray(error)-measured_error)) < 1e-10,
                    'Control policy returned incorrect tracking errors')
            # Control is frozen until the next step. Forward refresh includes the
            # current control in contact forces but never integrates or sets poses.
            mj.mj_forward(model, data)
            mj.mj_subtreeVel(model, data)
            require(np.array_equal(data.qpos, state_before[0]) and np.array_equal(data.qvel, state_before[1])
                    and float(data.time) == state_before[2], 'Controller/telemetry changed the physical state')
            require(np.all(np.isfinite(data.qacc)), 'Nonfinite acceleration')
            require(enabled == actuation_enabled(mj, model), 'Trial actuation mode changed')
            sat = audit_motor_output(mj, np, model, data, bindings, root_dofs)
            contact = observer.measure(data, CRITERIA['nonsole_force_threshold_N'])
            force = contact['floor_force_world_N']
            distance = contact['minimum_floor_contact_distance_m']
            active = contact['active_floor_contacts']
            require(np.array_equal(data.qpos, state_before[0]) and np.array_equal(data.qvel, state_before[1])
                    and float(data.time) == state_before[2], 'Contact observation changed physical state')
            contact_samples += active
            minimum_distance = min(minimum_distance, distance)
            peak_floor = max(peak_floor, float(force[2]))
            torque_max = float(np.max(np.abs(data.actuator_force)))
            max_torque = max(max_torque, torque_max)
            excess = limit_excess_deg(data, mapping, profile)
            max_limit = max(max_limit, excess)
            tilt = math.degrees(math.acos(max(-1., min(1., float(data.xmat[root_body, 8])))))
            z = float(data.xpos[root_body, 2])
            rms_error, max_error = joint_error_metrics(error, bindings)
            speed = float(np.linalg.norm(data.subtree_linvel[root_body]))
            nonsole += int(contact['nonsole_floor_support'])
            if step*h >= .5-1e-12:
                points = foot_points(np, data, mapping)
                if foot_origin is None:
                    foot_origin = points.copy()
                foot_drift = max(foot_drift, float(np.max(np.linalg.norm(points-foot_origin, axis=1))))
            if step*h >= duration_s-CRITERIA['tail_window_s']-1e-12:
                tail.append((z, tilt, rms_error, max_error, speed, float(force[2]), sat/len(bindings)))
            falling = check_fall and (z < CRITERIA['fall_root_height_m'] or tilt > CRITERIA['fall_tilt_deg'])
            record = {'time_seconds': float(data.time), 'qpos': data.qpos.tolist(),
                'target_qpos': current_target.tolist(),
                'qvel': data.qvel.tolist(), 'ctrl': data.ctrl.tolist(),
                'actuator_force_Nm': data.actuator_force.tolist(),
                'floor_force_world_N': force.tolist(), 'active_floor_contacts': active,
                'minimum_contact_distance_m': distance, 'pelvis_z_m': z,
                'root_tilt_deg': tilt, 'com_m': data.subtree_com[root_body].tolist(),
                'com_velocity_m_s': data.subtree_linvel[root_body].tolist(),
                'joint_rms_error_rad': rms_error, 'joint_max_error_rad': max_error,
                'saturated_channels': sat, 'joint_limit_excess_deg': excess,
                'self_contacts': contact['self_contacts'], 'self_gap_capped_m': contact['self_gap_capped_m'],
                'self_gap_pair': contact['self_gap_pair']}
            compressed.write((json.dumps(record, allow_nan=False, separators=(',', ':'))+'\n').encode())
            samples += 1
            if step % max(1, round(.01/h)) == 0 or step == steps or falling:
                actual = pp.canonical_from_qpos(rig, data.qpos, mapping, profile, initial['id'])
                bridge.compare_world(rig.forward(actual['local_rotations'], actual['root_position']),
                                     bridge.read_world(data, mapping), label+'/canonical')
                cc.write((json.dumps({'time_seconds': float(data.time), 'person': actual},
                        allow_nan=False, separators=(',', ':'))+'\n').encode())
                canonical_samples += 1
            second = int((step*h)+1e-9)
            if second != last_progress:
                print(f'STEP36_PROGRESS {label} t={step*h:.3f}s pelvis={z:.3f}m tilt={tilt:.2f}deg '
                      f'error_rms={math.degrees(rms_error):.2f}deg saturation={sat}/{len(bindings)}', flush=True)
                last_progress = second
            if falling:
                reason = 'fall_height_or_tilt'
                break
            if step == steps:
                break
            floor_impulse += force*h
            mj.mj_step(model, data)
            mj.mj_forward(model, data)
    # All output streams are closed before computing receipts.
    completed = step == steps and reason is None
    if tail:
        values = np.asarray(tail)
        tm = {'samples': len(tail), 'minimum_pelvis_z_m': float(min(values[:, 0])),
            'maximum_root_tilt_deg': float(max(values[:, 1])),
            'joint_rms_error_deg': math.degrees(float(np.sqrt(np.mean(values[:, 2]**2)))),
            'maximum_joint_error_deg': math.degrees(float(max(values[:, 3]))),
            'com_speed_rms_m_s': float(np.sqrt(np.mean(values[:, 4]**2))),
            'mean_floor_force_N': float(np.mean(values[:, 5])),
            'saturation_fraction': float(np.mean(values[:, 6]))}
    else:
        tm = {k: None for k in ('minimum_pelvis_z_m', 'maximum_root_tilt_deg', 'joint_rms_error_deg',
              'maximum_joint_error_deg', 'com_speed_rms_m_s', 'mean_floor_force_N', 'saturation_fraction')}
        tm['samples'] = 0
    final_com = np.asarray(data.subtree_com[root_body]).copy()
    final_v = np.asarray(data.subtree_linvel[root_body]).copy()
    result = {'label': label, 'completed': completed, 'stop_reason': reason,
        'powered': enabled, 'integration_steps': step, 'trace_samples': samples,
        'canonical_samples': canonical_samples, 'timestep_s': h, 'duration_s': float(data.time),
        'initial_pelvis_z_m': initial_pelvis, 'initial_com_m': initial_com.tolist(),
        'initial_com_velocity_m_s': initial_com_v.tolist(), 'final_com_m': final_com.tolist(),
        'final_com_velocity_m_s': final_v.tolist(), 'weight_N': mass*9.81,
        'peak_floor_vertical_force_N': peak_floor, 'minimum_contact_distance_m': minimum_distance,
        'maximum_limit_excess_deg': max_limit, 'maximum_actuator_axis_torque_Nm': max_torque,
        'foot_landmark_drift_after_half_second_m': foot_drift,
        'nonsole_support_samples': nonsole, 'active_contact_samples': contact_samples,
        'tail': tm, 'floor_impulse_world_Ns': floor_impulse.tolist(),
        'impulse_momentum_residual_Ns': (mass*(final_v-initial_com_v)-
            mass*np.asarray(model.opt.gravity)*float(data.time)-floor_impulse).tolist(),
        'pose_assignments_after_initialization': 0, 'external_forces_or_root_actuators': False,
        'trace_file': trace.name, 'trace_sha256': bridge.digest(trace.read_bytes()),
        'canonical_file': canonical_path.name, 'canonical_sha256': bridge.digest(canonical_path.read_bytes()),
        'model_disableflags': int(model.opt.disableflags),
        'motor_telemetry_audit': ('enabled_unit_axis_velocity_and_bounded_torque' if enabled
                                  else 'disabled_zero_motor_telemetry_and_forces; qvel_remains_physical'),
        'self_contact_observations': observer.summary(),
        'final_canonical_state': pp.canonical_from_qpos(rig, data.qpos, mapping, profile, initial['id'])}
    result['posture_hold'] = (hold_verdict(result) if not callable(target)
                              and duration_s == CRITERIA['duration_s'] else None)
    bridge.save_json_new(out/(label+'_summary.json'), result)
    print(f'STEP36_TRIAL_RECORDED {label} completed={completed} '
          f'hold={result["posture_hold"]["passed"] if result["posture_hold"] else "not_applicable"}', flush=True)
    return result


def run(args):
    import mujoco as mj
    import numpy as np
    start = time.monotonic()
    root = Path(args.project).resolve()
    bridge, rig, pp, ground, validate_scene, snapshots = bind(root)
    check_version(mj, bridge)
    clip, receipt, base_xml, profile, geoms, mass_record = accepted_inputs(
        root, bridge, rig, pp, ground, validate_scene, snapshots)
    for path in Path(__file__).resolve().parent.glob('*.py'):
        snapshots[str(path)] = path.read_bytes()
    require(args.output_name and all(c.isalnum() or c in '_-.' for c in args.output_name)
            and args.output_name not in ('.', '..'), 'Unsafe output name')
    out = ordinary(root, 'data/'+args.output_name)
    require(not out.exists(), 'Output exists; preserve it and inspect its report/failure instead of overwriting')
    out.mkdir()
    try:
        channels = channels_for(profile)
        xml = make_actuated_xml(base_xml, channels)
        bridge.write_new(out/'actuated_model.xml', xml.encode())
        snapshots[str(out/'actuated_model.xml')] = xml.encode()
        base = mj.MjModel.from_xml_string(base_xml)
        mapping = ground.bind_physical(mj, base, rig, profile, geoms, bridge)
        model = mj.MjModel.from_xml_string(xml)
        bindings, root_dofs = bind_actuators(mj, np, model, base, rig, profile, mapping, channels)
        for row in mass_record['bodies']:
            bid = mapping[row['frame']]['body_id']
            require(abs(float(model.body_mass[bid])-row['mass_kg']) < 1e-10 and
                    np.max(np.abs(model.body_inertia[bid]-row['principal_inertia_kg_m2'])) < 1e-10,
                    'Compiled mass/inertia differ from Step 35 receipt')
        bridge.save_json_new(out/'controller_profile.json', {
            'profile': PROFILE, 'channels': bindings, 'criteria': CRITERIA,
            'root_actuated': False,
            'law': 'clamp(kp*geodesic_joint_error + internal qfrc_bias - kd*joint_velocity, +/- axis_limit)',
            'derivative_term': 'Native affine actuator velocity bias; implicitfast handles its damping',
            'target': 'Stationary initial internal joint pose; no world/base/COM target feedback',
            'torque_limit_scope': 'Per actuator axis; ball-vector limit can reach sqrt(3)*per-axis limit',
            'mass_scope': 'UNCHANGED Step 35 geometry-derived 70 kg mannequin, not human mass/strength data'})
        print(f'STEP36_ACTUATED_MODEL_COMPILED channels={model.nu} free_root_dofs={len(root_dofs)}', flush=True)
        native = native_actuator_probe(mj, np, model, base, mapping, bindings, root_dofs,
            rig, profile, geoms, clip, pp, ground, bridge, channels)
        bridge.save_json_new(out/'actuation_report.json', native)
        nominal = copy.deepcopy(clip['frames'][0]['people'][0])
        nominal['id'] = 'physics_dancer_001'
        nominal['root_position'][:2] = [0., 0.]
        nominal['root_position'][2] += .001-pp.proxy_minimum_z(geoms,
            *rig.forward(nominal['local_rotations'], nominal['root_position']))
        target = np.asarray(pp.encode_qpos(rig, nominal, mapping, profile, model.nq))
        variants = [
            ('powered_no_contact', .001, .30, True, False, 0.),
            ('passive_1000hz', .001, CRITERIA['duration_s'], False, True, 0.),
            ('hold_1000hz', .001, CRITERIA['duration_s'], True, True, 0.),
            ('hold_2000hz', .0005, CRITERIA['duration_s'], True, True, 0.),
            ('tilt_forward_1000hz', .001, CRITERIA['duration_s'], True, True, -2.),
        ]
        trials = []
        airborne_check = None
        for label, h, duration, enabled, contacts, angle in variants:
            trial_model = mj.MjModel.from_xml_string(xml)
            trial_model.opt.timestep = h
            if not contacts:
                trial_model.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_CONTACT)
            if not enabled:
                trial_model.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_ACTUATION)
            initial = copy.deepcopy(nominal)
            if angle:
                initial['local_rotations'][rig.root] = list(bridge.axis_angle((1., 0., 0.), math.radians(angle)))
                # INITIAL placement only: do not start a tilted sole inside the floor.
                initial['root_position'][2] += .001-pp.proxy_minimum_z(geoms,
                    *rig.forward(initial['local_rotations'], initial['root_position']))
            result = run_trial(mj, np, trial_model, mapping, rig, profile, pp, ground, bridge,
                bindings, root_dofs, initial, target, label, duration, enabled, out, check_fall=contacts)
            if not contacts:
                n = result['integration_steps']; dt = result['timestep_s']
                expected = np.asarray(result['initial_com_m'])+np.asarray([0.,0.,-9.81])*dt*dt*n*(n+1)/2
                expected_v = np.asarray([0.,0.,-9.81])*n*dt
                pos_error = float(np.linalg.norm(np.asarray(result['final_com_m'])-expected))
                vel_error = float(np.linalg.norm(np.asarray(result['final_com_velocity_m_s'])-expected_v))
                require(result['active_contact_samples'] == 0 and result['peak_floor_vertical_force_N'] == 0.,
                        'Powered no-contact control has floor support')
                # Internal actuator motion makes this a numerical COM consistency
                # check, not the exact rigid-translation test in Step 35.
                require(result['completed'] and pos_error <= .005 and vel_error <= .05,
                        'Powered airborne COM deviates from gravity-only reference; investigate before standing claims')
                airborne_check = {'position_error_m': pos_error, 'velocity_error_m_s': vel_error,
                    'position_budget_m': .005, 'velocity_budget_m_s': .05,
                    'meaning': 'Numerical freefall COM check with internal actuation, not exact analytic dynamics of every limb'}
            trials.append(result)
        a, b = [next(t for t in trials if t['label'] == name) for name in ('hold_1000hz', 'hold_2000hz')]
        achieved = a['posture_hold']['passed'] and b['posture_hold']['passed']
        bridge.ensure_unchanged(snapshots)
        for trial in trials:
            for file_key, hash_key in (('trace_file', 'trace_sha256'), ('canonical_file', 'canonical_sha256')):
                require(bridge.digest((out/trial[file_key]).read_bytes()) == trial[hash_key],
                        'Output changed during experiment: '+trial[file_key])
        result = {'schema': 'dancemotion.posture_hold_experiment.v1',
            'status': 'POSTURE_HOLD_EXPERIMENT_COMPLETE',
            'actuation_status': native['status'],
            'standing_status': 'BOUNDED_POSTURE_HOLD_ESTABLISHED' if achieved else 'STANDING_NOT_ESTABLISHED',
            'audit_revision': 'actuation_mode_semantics.v2',
            'mujoco_version': mj.mj_versionString(), 'python_version': platform.python_version(),
            'accepted_ground_probe_sha256': bridge.digest(snapshots[str(root/'data/mujoco_step35/report.json')]),
            'source_sha256': receipt['source_sha256'],
            'base_model_sha256': receipt['model_sha256'], 'model_file': 'actuated_model.xml',
            'model_sha256': bridge.digest(xml.encode()), 'inputs_unchanged': True,
            'criteria': CRITERIA, 'controller': PROFILE, 'actuation_probe': native,
            'airborne_com_check': airborne_check,
            'implementation_sha256': {p.name: bridge.digest(p.read_bytes()) for p in Path(__file__).resolve().parent.glob('*.py')},
            'controller_profile_sha256': bridge.digest((out/'controller_profile.json').read_bytes()),
            'simulation_steps': sum(x['integration_steps'] for x in trials),
            'trials': trials, 'neutral_timestep_comparison': {
                'both_holds_passed': achieved,
                'final_com_difference_m': math.dist(a['final_com_m'], b['final_com_m']),
                'meaning': 'Two step sizes, no convergence proof; compare after behavioral outcomes'},
            'elapsed_seconds': time.monotonic()-start,
            'limitations': [
                'Experimental posture servo, not a COM/balance planner, learned controller or danced phrase.',
                'Target internal posture only. No root motor, welded foot, external support or per-step state resets.',
                'Engine bias feedforward applies through bounded internal torque channels; the free base receives none.',
                'Gains and torque bounds are engineering parameters, not human strength or motor calibration.',
                'Inherited geometry-derived masses and approximate articulated sole proxies remain uncalibrated.',
                'Ground contacts only. Self-contact and multiple interacting actors remain excluded.',
                'A passing nominal four-second hold is not general stability, disturbance recovery or biomechanical validity.',
                'Falls and failed hold criteria are retained outcomes; experiment completion is not standing success.',
                'Soft contact penetration is measured, not corrected in output. No Blender export or training labels generated.',
                'Canonical trace samples are at 100 Hz; dense native state/force traces include every integration state.',
                'Impulse residuals are diagnostic, not a validated force-conservation certificate.']}
        bridge.save_json_new(out/'report.json', result)
        print('POSTURE_HOLD_EXPERIMENT_COMPLETE', flush=True)
        print(result['standing_status'], flush=True)
        print('Report:', out/'report.json', flush=True)
        return result
    except BaseException as error:
        try:
            bridge.save_json_new(out/'failure.json', {'status': 'STEP36_EXECUTION_FAILED',
                'error_type': type(error).__name__, 'error': str(error),
                'partial_outputs_preserved': True, 'success_report_written': (out/'report.json').exists()})
        except Exception:
            pass
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project', default='.')
    p.add_argument('--output-name', default='mujoco_step36')
    try:
        run(p.parse_args())
    except Exception as error:
        print('STEP36_STOP:', error, file=sys.stderr, flush=True)
        traceback.print_exc()
        raise SystemExit(1)


if __name__ == '__main__':
    main()
