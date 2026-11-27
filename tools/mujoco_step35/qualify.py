#!/usr/bin/env python3
"""Step 35: qualify a mechanical mannequin's mapping, mass accounting and floor contact.

No authored pose is reimposed during integration. No actuator, tracking control,
external support or gravity compensation is used. Falls are expected, not fixed.
This is not a human physical model or a dynamically executable dance.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import importlib
import json
import math
from pathlib import Path
import platform
import sys
import time
import traceback

sys.dont_write_bytecode = True
from bootstrap import load_bridge


def validate_receipts(root, bridge, clip, snapshots):
    path = bridge.project_path(root, 'data/mujoco_step34/report.json')
    raw = path.read_bytes()
    report = bridge.strict_json(raw)
    bridge.require(report.get('status') == 'MUJOCO_POSE_BRIDGE_VERIFIED', 'Step 34 is not accepted')
    bridge.require(report.get('mujoco_version') == bridge.MUJOCO_VERSION, 'Step 34 engine version differs')
    bridge.require(report.get('adapter_sha256') == bridge.digest(Path(bridge.__file__).read_bytes()),
                   'Step 34 adapter receipt mismatch')
    bridge.require(report.get('source_manifest') == 'data/phrase_step33.json' and
                   report.get('accepted_inspection_report') == 'data/phrase_step33_inspection_rechecked_report.json',
                   'Step 34 receipt belongs to another checkpoint')
    for key, hash_key in [('source_manifest', 'source_sha256'),
                          ('accepted_inspection_report', 'accepted_inspection_report_sha256')]:
        p = bridge.project_path(root, report.get(key, ''))
        data = p.read_bytes()
        bridge.require(bridge.digest(data) == report.get(hash_key), f'Step 34 input changed: {p}')
        snapshots[str(p)] = data
    bridge.require(report.get('project_dependency_sha256') == bridge.EXPECTED_MODULES,
                   'Step 34 dependency receipt differs')
    states = sum(len(frame['people']) for frame in clip['frames'])
    bridge.require(report.get('person_states_checked') == states and
                   report.get('frame_count') == len(clip['frames']), 'Step 34 coverage mismatch')
    model_path = bridge.project_path(root, 'data/mujoco_step34/pose_model_NOT_PHYSICS.xml')
    model_raw = model_path.read_bytes()
    bridge.require(bridge.digest(model_raw) == report.get('model_sha256'), 'Step 34 XML changed')
    snapshots[str(path)] = raw
    snapshots[str(model_path)] = model_raw
    return report, bridge.digest(raw)


def bind_physical(mj, model, rig, profile, geom_specs, bridge):
    require = bridge.require
    require(model.nbody == len(rig.order)+1, 'Canonical body frames were removed or added')
    require(model.njnt == sum(s['type'] != 'fixed' for s in profile.values()), 'Physical joint count differs')
    require(model.nu == 0 and model.neq == 0, 'Unpowered model must have no actuators or equality supports')
    require(model.ngeom == len(geom_specs)+1, 'Unexpected physical collision geometry')
    require(not any(float(x) != 0 for x in model.body_gravcomp), 'Gravity compensation is forbidden')
    mapping, addresses = {}, set()
    types = {'free': mj.mjtJoint.mjJNT_FREE, 'ball': mj.mjtJoint.mjJNT_BALL,
             'hinge': mj.mjtJoint.mjJNT_HINGE}
    for name in rig.order:
        bid = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, 'body_'+name))
        jid = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, 'joint_'+name))
        require(bid > 0, f'Missing canonical frame: {name}')
        parent = rig.joints[name].parent
        require(int(model.body_parentid[bid]) == (0 if parent is None else mapping[parent]['body_id']),
                f'Physical parent differs: {name}')
        kind = profile[name]['type']
        if kind == 'fixed':
            require(jid == -1, f'Fixed frame unexpectedly moves: {name}')
            address, width = None, 0
        else:
            require(jid >= 0 and int(model.jnt_type[jid]) == int(types[kind]), f'Wrong joint type: {name}')
            require(int(model.jnt_bodyid[jid]) == bid, f'Wrong joint owner: {name}')
            address = int(model.jnt_qposadr[jid])
            width = {'free': 7, 'ball': 4, 'hinge': 1}[kind]
            slots = set(range(address, address+width))
            require(not addresses.intersection(slots), 'Overlapping qpos slots')
            addresses.update(slots)
        mapping[name] = {'body_id': bid, 'joint_id': jid, 'qpos_address': address,
                         'qpos_width': width, 'kind': kind}
    require(addresses == set(range(model.nq)), 'Incomplete physical qpos mapping')
    return mapping


def compiled_geometry_audit(mj, np, model, data, geom_specs, canonical, bridge):
    """Check rigid transforms/support against the explicitly APPROXIMATE proxy.

A mesh support check uses 26 fixed directions. It is not a full surface/Hausdorff
certificate, and must not be described as equality to the deforming slipper.
"""
    from physical_profile import proxy_world_points, GEOMETRY_TOLERANCE_M
    positions, orientations = canonical
    directions = np.array([(x, y, z) for x in (-1.,0.,1.) for y in (-1.,0.,1.)
                           for z in (-1.,0.,1.) if (x,y,z) != (0.,0.,0.)])
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    max_error = 0.
    for g in geom_specs:
        gid = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, g['name']))
        bridge.require(gid >= 0, 'Missing geom '+g['name'])
        center = np.array(data.geom_xpos[gid])
        matrix = np.array(data.geom_xmat[gid]).reshape(3,3)
        ref = np.array(proxy_world_points(g, positions, orientations))
        if g['type'] == 'mesh':
            mid = int(model.geom_dataid[gid])
            start, n = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
            world = np.array(model.mesh_vert[start:start+n]) @ matrix.T + center
            error = float(np.max(np.abs(np.max(world @ directions.T, axis=0) -
                                       np.max(ref @ directions.T, axis=0))))
        else:
            bridge.require(abs(float(model.geom_size[gid,0])-g['radius']) < 1e-12, 'Radius changed')
            if g['type'] == 'sphere':
                error = float(np.linalg.norm(center-ref[0]))
            else:
                half = float(model.geom_size[gid,1])
                endpoints = (center-matrix[:,2]*half, center+matrix[:,2]*half)
                error = min(max(float(np.linalg.norm(endpoints[i]-ref[i])) for i in (0,1)),
                            max(float(np.linalg.norm(endpoints[i]-ref[1-i])) for i in (0,1)))
        bridge.require(error <= GEOMETRY_TOLERANCE_M,
                       f'Compiled proxy mismatch {g["name"]}: {error:.9g} m')
        max_error = max(max_error, error)
    return max_error


def contact_measurements(mj, np, model, data, floor_id, bridge):
    """World force on actor, using MuJoCo's contact frame and geom ordering."""
    total = np.zeros(3)
    minimum = 0.
    names = set()
    active = 0
    for i in range(data.ncon):
        c = data.contact[i]
        a, b = int(c.geom1), int(c.geom2)
        bridge.require((a == floor_id) != (b == floor_id),
                       'Unexpected actor-actor/environment contact in ground-only experiment')
        force = np.zeros(6)
        mj.mj_contactForce(model, data, i, force)
        bridge.require(np.all(np.isfinite(force)) and force[0] >= -1e-8,
                       'Nonfinite or tensile contact force')
        if c.efc_address >= 0 and force[0] > 0:
            active += 1
        world = np.asarray(c.frame).reshape(3,3).T @ force[:3]
        total += world if a == floor_id else -world
        minimum = min(minimum, float(c.dist))
        other = b if a == floor_id else a
        names.add(mj.mj_id2name(model, mj.mjtObj.mjOBJ_GEOM, other))
    return total, minimum, active, names


def run_trial(mj, np, model, mapping, rig, profile, geoms, initial, duration,
              label, bridge, trace_path=None):
    """One initialization, then mj_step only advances state. No pose resets in loop."""
    from physical_profile import encode_qpos, canonical_from_qpos, proxy_minimum_z
    from surface_geometry import evaluate_surface, body_capsules
    require = bridge.require
    data = mj.MjData(model)
    data.qpos[:] = encode_qpos(rig, initial, mapping, profile, model.nq)
    data.qvel[:] = 0
    mj.mj_forward(model, data)
    mj.mj_subtreeVel(model, data)
    root_id = mapping[rig.root]['body_id']
    initial_com = np.array(data.subtree_com[root_id])
    initial_qpos = data.qpos.copy()
    floor_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, 'floor'))
    mass = float(np.sum(model.body_mass))
    h = float(model.opt.timestep)
    count = round(duration/h)
    require(count > 0 and abs(count*h-duration) < 1e-12, 'Trial duration is not an exact step count')
    impulse = np.zeros(3)
    first_contact = None
    max_force = min_distance = max_speed = 0.
    all_contact_names = set()
    min_proxy, min_visual, mismatch = math.inf, math.inf, 0.
    contacts_seen = 0
    warnings_count = int(mj.mjtWarning.mjNWARNING)
    stream = trace_path.open('x') if trace_path else None
    try:
        for step in range(count+1):
            require(abs(float(data.time)-step*h) < 1e-9, 'Clock jumped or engine reset unexpectedly')
            require(np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel)) and
                    np.all(np.isfinite(data.qacc)), 'Nonfinite dynamics state')
            warnings = {str(i): int(data.warning[i].number) for i in range(warnings_count)
                        if data.warning[i].number}
            require(not warnings, f'Engine warnings in {label}: {warnings}')
            require(np.all(data.qfrc_applied == 0) and np.all(data.xfrc_applied == 0),
                    'Unpowered trial contains externally applied forces')
            force, distance, active, names = contact_measurements(mj, np, model, data, floor_id, bridge)
            max_force = max(max_force, float(force[2]))
            min_distance = min(min_distance, distance)
            max_speed = max(max_speed, float(np.linalg.norm(data.qvel)))
            all_contact_names.update(names)
            contacts_seen += active
            if active and first_contact is None:
                first_contact = float(data.time)
            # Save every state, including the last one, at the actual physics clock.
            if stream:
                record = {'time_seconds': float(data.time), 'qpos': data.qpos.tolist(),
                          'qvel': data.qvel.tolist(), 'floor_force_world_N': force.tolist(),
                          'active_floor_contacts': active,
                          'minimum_contact_distance_m': distance}
                stream.write(json.dumps(record, allow_nan=False, separators=(',', ':'))+'\n')
            if step % max(1, round(.01/h)) == 0 or step == count:
                actual = canonical_from_qpos(rig, data.qpos, mapping, profile, initial['id'])
                canonical = rig.forward(actual['local_rotations'], actual['root_position'])
                bridge.compare_world(canonical, bridge.read_world(data, mapping), label+'/dynamic_roundtrip')
                proxy_z = proxy_minimum_z(geoms, *canonical)
                visual_z = evaluate_surface(*canonical, body_capsules(rig))['minimum_clearance']
                min_proxy, min_visual = min(min_proxy, proxy_z), min(min_visual, visual_z)
                mismatch = max(mismatch, abs(proxy_z-visual_z))
            if step == count:
                break
            impulse += force*h
            mj.mj_step(model, data)
            # Refresh derived telemetry at the NEW state. This does not integrate or reset qpos.
            mj.mj_forward(model, data)
            mj.mj_subtreeVel(model, data)
        final_com = np.array(data.subtree_com[root_id])
        final_v = np.array(data.subtree_linvel[root_id])
        momentum_residual = mass*final_v - mass*np.array(model.opt.gravity)*duration - impulse
        return {'label': label, 'simulation_steps': count, 'timestep_seconds': h,
            'duration_seconds': float(data.time), 'initial_com_m': initial_com.tolist(),
            'final_com_m': final_com.tolist(), 'final_com_velocity_m_s': final_v.tolist(),
            'maximum_qpos_change': float(np.max(np.abs(data.qpos-initial_qpos))),
            'maximum_generalized_speed_norm': max_speed,
            'floor_impulse_world_Ns': impulse.tolist(),
            'contact_impulse_momentum_residual_Ns': momentum_residual.tolist(),
            'first_positive_floor_force_time_s': first_contact,
            'maximum_floor_vertical_force_N': max_force,
            'minimum_contact_distance_m': min_distance,
            'sampled_minimum_collision_surface_z_m': min_proxy,
            'sampled_minimum_reference_render_surface_z_m': min_visual,
            'sampled_collision_vs_render_minimum_z_gap_m': mismatch,
            'contacting_geometries': sorted(all_contact_names),
            'active_contact_samples': contacts_seen,
            'external_actuation_or_support': False,
            'pose_assignments_after_initialization': 0,
            'trace_sha256': None,
            'final_canonical_state': canonical_from_qpos(rig, data.qpos, mapping, profile, initial['id'])}
    finally:
        if stream:
            stream.close()


def require_freefall(result, gravity, require):
    """Independent semi-implicit Euler translational expectation in uniform gravity."""
    h, n = result['timestep_seconds'], result['simulation_steps']
    initial, actual = result['initial_com_m'], result['final_com_m']
    expected = [initial[i]+.5*gravity[i]*h*h*n*(n+1) for i in range(3)]
    expected_v = [x*h*n for x in gravity]
    pos_error = math.dist(expected, actual)
    vel_error = math.dist(expected_v, result['final_com_velocity_m_s'])
    require(result['active_contact_samples'] == 0 and result['maximum_floor_vertical_force_N'] == 0,
            'Freefall control unexpectedly has floor forces')
    require(pos_error < 1e-7 and vel_error < 1e-7,
            f'Freefall mismatch: position={pos_error:g}, velocity={vel_error:g}')
    return {'position_error_m': pos_error, 'velocity_error_m_s': vel_error,
            'reference': 'Uniform gravity, zero initial velocity, semi-implicit translation: g*h^2*N*(N+1)/2'}


def run(args):
    start = time.monotonic()
    root = Path(args.project).resolve()
    print('STEP35_INPUT_CHAIN_CHECK', flush=True)
    bridge, snapshots = load_bridge(root)
    rig, _, validate_scene, project_sources = bridge.bind_project(root)
    snapshots.update(project_sources)
    clip, receipts, ids = bridge.validate_evidence(root, 'data/phrase_step33.json',
        'data/phrase_step33_inspection_rechecked_report.json', validate_scene)
    snapshots.update(receipts)
    prior, prior_sha = validate_receipts(root, bridge, clip, snapshots)
    for path in Path(__file__).resolve().parent.iterdir():
        if path.is_file() and path.suffix in ('.py','.sh'):
            snapshots[str(path)] = path.read_bytes()
    import physical_profile as pp
    mj, np = importlib.import_module('mujoco'), importlib.import_module('numpy')
    require = bridge.require
    require(str(mj.mj_versionString()) == bridge.MUJOCO_VERSION and
            str(mj.__version__) == bridge.MUJOCO_VERSION, 'Use the accepted Step 34 MuJoCo 3.14.0 environment')
    require(args.output_name and all(c.isalnum() or c in '_.-' for c in args.output_name) and
            args.output_name not in ('.','..'), 'Unsafe output name')
    out = bridge.project_path(root, 'data/'+args.output_name)
    require(not out.exists(), f'Output already exists: {out}; retain it, use a fresh --output-name for an intentional retry')
    out.mkdir()
    try:
        profile, geoms = pp.joint_profile(rig), pp.proxy_geometries(rig)
        bridge.save_json_new(out/'physical_profile.json', pp.profile_record(rig, profile, geoms))
        xml = pp.make_xml(rig, profile, geoms)
        bridge.write_new(out/'physics_model.xml', xml.encode())
        snapshots[str(out/'physics_model.xml')] = xml.encode()
        model = mj.MjModel.from_xml_string(xml)
        data = mj.MjData(model)
        mapping = bind_physical(mj, model, rig, profile, geoms, bridge)
        bridge.save_json_new(out/'joint_mapping.json', mapping)
        mass = float(np.sum(model.body_mass))
        require(abs(mass-pp.DESIGN_MASS_KG) < 1e-9, 'Compiled design mass mismatch')
        mass_table = []
        for name, entry in mapping.items():
            bid = entry['body_id']
            m = float(model.body_mass[bid])
            inertia = model.body_inertia[bid].tolist()
            require(m >= 0 and all(math.isfinite(x) and x >= 0 for x in inertia), 'Invalid native inertial properties')
            if m > 0:
                require(min(inertia) > 0 and max(inertia) <= sum(inertia)-max(inertia)+1e-10,
                        f'Inertia triangle inequality or positivity failed: {name}')
            mass_table.append({'frame': name, 'joint_type': profile[name]['type'], 'mass_kg': m,
                               'center_of_mass_local_m': model.body_ipos[bid].tolist(),
                               'principal_inertia_kg_m2': inertia,
                               'principal_inertia_frame_quaternion': model.body_iquat[bid].tolist()})
        bridge.save_json_new(out/'mass_properties.json', {'total_mass_kg': mass, 'bodies': mass_table,
            'meaning': 'Engineering geometric mass profile, not measured human segment masses.'})
        print(f'STEP35_PHYSICAL_MODEL_COMPILED mass={mass:.6f} kg nq={model.nq} nv={model.nv}', flush=True)
        max_position = max_orientation = max_proxy = max_support = max_displacement = 0.
        states = 0
        for ordinal, frame in enumerate(clip['frames'], 1):
            for person in frame['people']:
                data.qpos[:] = pp.encode_qpos(rig, person, mapping, profile, model.nq)
                mj.mj_kinematics(model, data)
                expected = rig.forward(person['local_rotations'], person['root_position'])
                pe, qe = bridge.compare_world(expected, bridge.read_world(data, mapping), f'physical_pose/frame={frame["frame"]}/{person["id"]}')
                decoded = pp.canonical_from_qpos(rig, data.qpos, mapping, profile, person['id'])
                bridge.compare_world(expected, rig.forward(decoded['local_rotations'], decoded['root_position']), 'physical_roundtrip')
                max_proxy = max(max_proxy, compiled_geometry_audit(mj, np, model, data, geoms, expected, bridge))
                support, displacement = pp.source_proxy_audit(rig, person, geoms)
                max_position, max_orientation = max(max_position, pe), max(max_orientation, qe)
                max_support, max_displacement = max(max_support, support), max(max_displacement, displacement)
                states += 1
            if ordinal == 1 or ordinal % 32 == 0 or ordinal == len(clip['frames']):
                print(f'STEP35_SOURCE_PROFILE_CHECK {ordinal}/{len(clip["frames"])} states={states}', flush=True)
        require(max_support <= 1e-9, 'Shoe minimum-height agreement failed on the accepted source poses')
        # This is a declared fixture-bound displacement, NOT full surface equality.
        require(max_displacement <= .025, 'Rigid foot proxy exceeds the 25 mm corresponding-vertex fixture budget')
        initial = copy.deepcopy(clip['frames'][0]['people'][0])
        initial['id'] = 'physics_dancer_001'
        initial['root_position'][:2] = [0., 0.]
        # Geometry: set initial clearance by measured proxy geometry, not a magic root height.
        canonical = rig.forward(initial['local_rotations'], initial['root_position'])
        initial['root_position'][2] += .02-pp.proxy_minimum_z(geoms, *canonical)
        print('STEP35_ZERO_GRAVITY_CONTROL', flush=True)
        zero_model = mj.MjModel.from_xml_string(xml)
        zero_model.opt.gravity[:] = 0
        zero = run_trial(mj, np, zero_model, mapping, rig, profile, geoms, initial, .1, 'zero_gravity', bridge)
        require(zero['maximum_qpos_change'] < 1e-10, 'Unpowered zero-gravity model moved')
        require_freefall(zero, [0.,0.,0.], require)
        print('STEP35_FREEFALL_CONTROL', flush=True)
        high = copy.deepcopy(initial)
        high['root_position'][2] += .28
        free = run_trial(mj, np, model, mapping, rig, profile, geoms, high, .1, 'freefall', bridge)
        free_audit = require_freefall(free, [0.,0.,-pp.G], require)
        print('STEP35_CONTACT_DISABLED_CONTROL', flush=True)
        disabled_model = mj.MjModel.from_xml_string(xml)
        disabled_model.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_CONTACT)
        disabled = run_trial(mj, np, disabled_model, mapping, rig, profile, geoms, initial, .30, 'contact_disabled', bridge)
        disabled_audit = require_freefall(disabled, [0.,0.,-pp.G], require)
        require(disabled['sampled_minimum_collision_surface_z_m'] < -.30, 'No-contact control did not cross the floor')
        drops = []
        for h in (.001, .0005):
            rate = round(1/h)
            print(f'STEP35_UNPOWERED_DROP {rate} Hz (no pose overwrite, no controller)', flush=True)
            drop_model = mj.MjModel.from_xml_string(pp.make_xml(rig, profile, geoms, timestep=h))
            drop_mapping = bind_physical(mj, drop_model, rig, profile, geoms, bridge)
            trace = out/f'drop_{rate}hz.jsonl'
            result = run_trial(mj, np, drop_model, drop_mapping, rig, profile, geoms, initial,
                               .30, f'drop_{rate}hz', bridge, trace)
            # Stream must be closed before computing the final receipt.
            result['trace_sha256'] = bridge.digest(trace.read_bytes())
            require(result['active_contact_samples'] > 0 and result['maximum_floor_vertical_force_N'] > 1,
                    'Drop did not produce an upward floor reaction')
            require(result['minimum_contact_distance_m'] >= -.01 and
                    result['sampled_minimum_collision_surface_z_m'] >= -.01,
                    'Collision proxy exceeded the declared 10 mm penetration budget')
            require(result['first_positive_floor_force_time_s'] is not None and
                    .03 < result['first_positive_floor_force_time_s'] < .15,
                    'Unexpected first-contact time for the 20 mm drop')
            require(result['final_com_m'][2] > disabled['final_com_m'][2]+.10,
                    'Ground reaction did not arrest the fall relative to the no-contact control')
            result['trace_file'] = trace.name
            drops.append(result)
            print(f'STEP35_DROP_FINISHED {rate} Hz contacts={result["active_contact_samples"]} min_distance={result["minimum_contact_distance_m"]:.6g} m', flush=True)
        refinement = {'final_com_difference_m': math.dist(drops[0]['final_com_m'], drops[1]['final_com_m']),
            'first_contact_time_difference_s': abs(drops[0]['first_positive_floor_force_time_s']-drops[1]['first_positive_floor_force_time_s']),
            'meaning': 'Two-step-size sensitivity measurement, not a convergence proof.'}
        require(refinement['final_com_difference_m'] < .02, 'Step-size sensitivity exceeded 20 mm COM budget')
        bridge.ensure_unchanged(snapshots)
        result = {'schema': 'dancemotion.mujoco_ground_probe.v1',
            'status': 'MUJOCO_GROUND_PROBE_VERIFIED',
            'mujoco_version': str(mj.mj_versionString()), 'python_version': platform.python_version(),
            'accepted_pose_bridge_report_sha256': prior_sha,
            'source_sha256': prior['source_sha256'], 'inputs_unchanged': True,
            'model_file': 'physics_model.xml', 'model_sha256': bridge.digest(xml.encode()),
            'profile': pp.PROFILE_ID, 'total_mass_kg': mass,
            'canonical_frames': len(rig.order), 'nq': int(model.nq), 'nv': int(model.nv),
            'joints': pp.profile_record(rig, profile, geoms)['joint_kinds'],
            'source_states_checked': states, 'source_joint_position_error_m': max_position,
            'source_joint_orientation_component_error': max_orientation,
            'compiled_proxy_geometry_support_error_m': max_proxy,
            'source_shoe_vs_proxy_minimum_z_error_m': max_support,
            'source_corresponding_proxy_vertex_displacement_m': max_displacement,
            'zero_gravity_control': zero, 'freefall_control': free, 'freefall_audit': free_audit,
            'contact_disabled_control': disabled, 'contact_disabled_freefall_audit': disabled_audit,
            'unpowered_drops': drops, 'step_size_comparison': refinement,
            'simulation_steps': sum(x['simulation_steps'] for x in [zero,free,disabled,*drops]),
            'elapsed_seconds': time.monotonic()-start,
            'limitations': [
                'One reference-shaped engineering mannequin; not anthropometric mass, inertia or human joint limits.',
                'Convex foot sections preserve a segmented arch but differ from the deforming reference shoe at the flexible MTP connector. No complete surface-equivalence claim.',
                'Source-pose support/vertex comparisons and dynamic minimum-height samples are not a global surface-distance certificate.',
                'Ground contacts only; self-collisions and simultaneous multiple people are excluded from this experiment.',
                'No actuators, controller, balance, support-phase planning, muscle model or dynamically performed choreography.',
                'A passive fall is expected. Passing does not mean this mannequin can stand or execute the target phrase.',
                '10 mm is a numerical contact-penetration experiment budget, not allowed geometric error for production training labels.',
                'Contact-impulse residual is reported diagnostically; it is not gated as a validated momentum-conservation result.',
                'Two timesteps give a sensitivity check only; contact coefficients are engineering choices, not calibrated measurements.',
                'No Blender source, geometry, lights, cameras, animations or training dataset changed.']}
        # All file outputs already exist; report is the final success receipt.
        bridge.save_json_new(out/'report.json', result)
        print('MUJOCO_GROUND_PROBE_VERIFIED', flush=True)
        print('Actual integration steps:', result['simulation_steps'], '| No controller or balance claim.', flush=True)
        print('Report:', out/'report.json', flush=True)
        return result
    except BaseException as error:
        try:
            bridge.save_json_new(out/'failure.json', {'status': 'MUJOCO_GROUND_PROBE_FAILED',
                'error_type': type(error).__name__, 'error': str(error),
                'success_report_written': (out/'report.json').exists()})
        except Exception:
            pass
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', default='.')
    parser.add_argument('--output-name', default='mujoco_step35')
    try:
        run(parser.parse_args())
    except Exception as error:
        print(f'STEP35_STOP: {error}', file=sys.stderr, flush=True)
        traceback.print_exc()
        raise SystemExit(1)


if __name__ == '__main__':
    main()
