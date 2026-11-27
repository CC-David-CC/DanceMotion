"""Recheck Step68 copied meshes with the unchanged joint/material ray APIs.

This module owns case inventory and receipt binding. Tessellation validation,
camera domains, first-hit queries and material exposure remain in Steps54/59/62.
The recheck runs outside Blender, using the same inherited intersection method.
"""
from __future__ import annotations

from collections import Counter
import math
import sys

from dm68_common import *


def measurement_counts(case, source):
    """The frozen single-actor, six-time, five-view measurement budget."""
    require(case['name'] in CASE_NAMES and case['work'] == WORK + '/' + case['name'],
            'Unknown exposure case or evidence directory')
    frames = case['source_frames']
    require(isinstance(frames, list) and len(frames) == 6 and frames == sorted(set(frames))
            and frames[0] == 1 and frames[-1] == 1401, 'Original six-time selection changed')
    require(case['actor_ids'] == ['dancer_001']
            and case['camera_order'] == [*FIXED, MOVING], 'Exposure actor/camera inventory changed')
    require(source['fps'] == 100 and len(source['frames']) == 1401, 'Original recording clock changed')
    for f in frames:
        original = source['frames'][f - 1]
        require(original['frame'] == f and [p['id'] for p in original['people']] == case['actor_ids'],
                'Selected original state or actor identity changed')
    require([source['frames'][f - 1]['time_seconds'] for f in frames] == case['timestamps_seconds'],
            'Original selected timestamps changed')
    require(case['counts'] == {'world_timestamps': 6, 'people': 1, 'images_reused': 30,
                'timestamped_joint_targets': 192, 'joint_queries': 960, 'surface_queries': 12420,
                'persistent_material_samples': 414, 'native_mesh_snapshots': 6,
                'camera_subset_checks': 192}, 'Frozen per-case workload changed')
    # Subset checks belong to the subsequent Catalog audit; no such claim is
    # made by native extraction or mesh/ray recomputation alone.
    return {**{key: value for key, value in case['counts'].items() if key != 'camera_subset_checks'},
            'fixed_images_reused': 24, 'moving_images_reused': 6,
            'original_fixed_room_projection_checks': 768}


def check_capture_geometry(frame, snapshot, material, case):
    """Bind the original scene to all five actual image witnesses at this time."""
    names = [view['camera_id'] for view in frame['views']]
    require(len(names) == len(set(names)) == 5 and set(names) == set(case['camera_order']),
            'Wrong original camera observation inventory')
    require(set(snapshot['cameras']) == set(FIXED) | {'inspection_camera'},
            'Measurement must retain the original cameras without adding a moving-camera object')
    for view in frame['views']:
        name, witness = view['camera_id'], view['image']['native_witness']
        require(witness['source_frame'] == frame['truth']['source_frame'] and witness['active_camera'] == name,
                'Image/native sample identity changed')
        require(view['camera']['native_signature'] == witness['camera_signature'],
                'Measured camera differs from original captured native calibration')
        if name in FIXED:
            require(witness['scene_snapshot_before'] == witness['scene_snapshot_after'] == snapshot['sha256'],
                    'Copied scene differs from original fixed RGB geometry')
            require(view['camera']['native_signature'] == snapshot['cameras'][name],
                    'Original fixed-camera calibration changed')
        else:
            require(name == MOVING, 'Unknown added-camera witness')
            require(witness['original_snapshot_before'] == witness['original_snapshot_after'] == snapshot,
                    'Copied scene differs from original moving RGB geometry')
            require(witness['materials_before'] == witness['materials_after'] == material['fingerprint'],
                    'Original moving image and copied scene materials differ')


def frame_native_reference(frame):
    """Pass the existing moving-image native witness to Step59's sample checker."""
    moving = [view for view in frame['views'] if view['camera_id'] == MOVING]
    require(len(moving) == 1, 'Missing or duplicated moving-camera observation')
    witness = moving[0]['image']['native_witness']
    return {**frame, 'native': {'original_snapshot': witness['original_snapshot_before'],
                               'materials': witness['materials_before']}}


def check_camera_domains(domains, case):
    """Retain the original full-body framing requirement for every camera.

This is evaluated mesh/frustum containment, separate from surface obstruction.
No exposed/occluded outcome or exposure count is required by this check.
"""
    require(set(domains) == set(case['camera_order']), 'Camera-domain inventory differs')
    for name, value in domains.items():
        require(value['schema'] == 'dancemotion.actor_frustum_measurement.v1'
                and set(value['actors']) == set(case['actor_ids']), 'Domain actor inventory or schema differs')
        require(value['relation'] == 'full' and value['body_geometry_in_view'] is True
                and all(actor['relation'] == 'full' for actor in value['actors'].values()),
                'Retained full-body framing disagrees with copied mesh domain: ' + name)


def record_counts(frame, record, surface_plan, states):
    """Check complete target/view inventories before counting inherited results."""
    require(record['world_sample_id'] == frame['world_id']
            and record['source_frame'] == frame['truth']['source_frame']
            and record['time_seconds'] == frame['truth']['time_seconds'], 'Evidence world/time changed')
    require(set(record['views']) == {view['id'] for view in frame['views']}, 'Evidence view inventory differs')
    targets = {(person['id'], joint) for person in frame['truth']['people'] for joint in person['joints_world_m']}
    joints, surfaces = Counter(), Counter()
    for view in frame['views']:
        measured = record['views'][view['id']]
        require(measured['observation_id'] == view['observation_id'] and measured['camera_id'] == view['camera_id'],
                'Evidence observation/camera identity changed')
        addresses = [(query['person_id'], query['joint']) for query in measured['joint_queries']]
        require(len(addresses) == len(set(addresses)) == len(targets) and set(addresses) == targets,
                'Joint measurements dropped or duplicated a target')
        require(set(measured['surface_samples']) == set(surface_plan['samples']),
                'Persistent material sample inventory differs')
        require(all(item['state'] in states for item in measured['surface_samples'].values()),
                'Unknown measured material state')
        joints.update(query['surface']['classification'] for query in measured['joint_queries'])
        surfaces.update(item['state'] for item in measured['surface_samples'].values())
    return joints, surfaces


def verify_measurements(root, case, source, captures, modules):
    require('bpy' not in sys.modules, 'Run the mesh/ray recheck in ordinary Python outside Blender')
    require(case == case_spec(root, case['name']), 'Case differs from its frozen specification')
    expected_counts = measurement_counts(case, source)
    require(read(root, case['source']) == source, 'Passed source differs from saved bytes')
    package_check(HERE)
    recheck(root, checkpoint()['files'])
    core, g, measure = (modules[name] for name in ('capture_core', 'dm54_geometry', 'dm59_measure'))
    work = case['work']
    require(not safe(root, work + '/native_failure.json', exists=False).exists(),
            'Preserve failed native evidence; no success over a failure receipt')
    summary = read(root, work + '/measurements.json')
    require(summary['schema'] == 'dancemotion.step68.native_measurement.v1'
            and summary['status'] == 'NEW_MOTION_NATIVE_EVIDENCE_WRITTEN'
            and summary['case'] == case['name'], 'Incomplete or wrong-case native measurement')
    require(summary['blender_version'] == '5.0.1' and summary['semantics'] == measure.SEMANTICS,
            'Measurement engine qualification or inherited semantics changed')
    require(summary['new_rgb_images_in_measurement_pass'] == summary['simulation_steps'] == 0
            and summary['animation_rebuilt'] is False and summary['native_scene_saved'] is False
            and summary['measurement_added_camera_objects'] == 0 and summary['learned_inference'] is False,
            'Native measurement changed its scope')
    require(summary['source_frames'] == case['source_frames']
            and [sample['source_frame'] for sample in summary['samples']] == case['source_frames'],
            'Missing or duplicated native sample')
    require(type(summary['elapsed_seconds']) in (int, float) and math.isfinite(summary['elapsed_seconds'])
            and summary['elapsed_seconds'] >= 0, 'Invalid native duration')
    bound = measurement_input_bindings(root, case, captures)
    require(summary['input_sha256'] == bound and case['blend'] in bound, 'Native input binding differs')
    recheck(root, bound)
    for name, key in (('surface_plan.json', 'surface_plan_sha256'), ('native_controls.json', 'native_controls_sha256')):
        require(sha(safe(root, work + '/' + name)) == summary[key], 'Native evidence hash differs: ' + name)
    modules['dm59_verify'].check_controls(read(root, work + '/native_controls.json'))
    room = summary['room']
    require(room['status'] == 'BOX_STAGE_NATIVE_VERIFIED' and room['room_surfaces_checked'] == 6
            and room['perspective_projection_checks'] == expected_counts['original_fixed_room_projection_checks']
            and room['projection_tolerance_px'] == core.PROJECTION_TOLERANCE_PX == .002
            and type(room['maximum_projection_error_px']) in (int, float)
            and 0 <= room['maximum_projection_error_px'] <= .002,
            'Native original-room/fixed-camera audit incomplete')
    capsules = modules['surface_geometry'].body_capsules(modules['kinematics'].make_dancer())
    registry = g.registry_for(case['actor_ids'], capsules, source['stage'])
    require(summary['registry'] == registry, 'Single-actor mesh registry changed')
    material_plan = read(root, work + '/surface_plan.json')
    require(material_plan['surface_endpoint_tolerance_m'] == measure.SURFACE_TOLERANCE_M == 1e-7,
            'Material endpoint tolerance changed')
    require(len(material_plan['samples']) == expected_counts['persistent_material_samples']
            and Counter(s['owner_id'] for s in material_plan['samples'].values()) == Counter({'dancer_001': 414}),
            'Complete single-actor material sample inventory changed')
    joined = modules['dm65_catalog'].identity_rows(source, captures, modules)
    frames = {row['truth']['source_frame']: row for row in joined['frames']}
    require(sorted(frames) == case['source_frames'], 'Joined original-world inventory differs')
    measurements, domains = {}, {}
    joints, surfaces = Counter(), Counter()
    materials = None
    for index, sample in enumerate(summary['samples'], 1):
        f, frame = sample['source_frame'], frames[sample['source_frame']]
        require(sample['mesh_file'] == f'{work}/meshes_{f:06d}.json.gz'
                and sample['evidence_file'] == f'{work}/evidence_{f:06d}.json', 'Unexpected native evidence path')
        for kind in ('mesh', 'evidence'):
            require(sha(safe(root, sample[kind + '_file'])) == sample[kind + '_sha256'], 'Native evidence file changed')
        evidence = modules['dm59_common'].load_mesh(safe(root, sample['mesh_file']))
        modules['dm59_verify'].check_sample(sample, evidence, frame_native_reference(frame), registry, modules)
        check_capture_geometry(frame, g.snapshot_from_evidence(evidence), sample['opaque_materials'], case)
        if materials is None:
            materials = sample['opaque_materials']
        require(sample['opaque_materials'] == materials, 'Opaque profile changed across sampled time')
        require(sample['lighting_audit'] == room['lighting_check'], 'Source lighting changed across sampled time')
        if index == 1:
            require(measure.surface_plan(evidence, registry) == material_plan, 'Material plan does not reproduce')
        geometry = g.world_geometry(evidence, registry)
        domain = {view['camera_id']: modules['dm62_domain'].measure_domain(geometry, view['camera']) for view in frame['views']}
        check_camera_domains(domain, case)
        g.close_records(sample['camera_domains'], domain)
        expected = measure.measure_frame(frame, frame['views'], evidence, material_plan, modules)
        actual = read(root, sample['evidence_file'])
        g.close_records(actual, expected)
        joint_counts, surface_counts = record_counts(frame, actual, material_plan, measure.STATES)
        joints.update(joint_counts)
        surfaces.update(surface_counts)
        measurements[f], domains[f] = actual, domain
        print(f'STEP68_SEPARATE_PROCESS_RAY_RECHECK case={case["name"]} {index}/6 frame={f} views=5', flush=True)
    require(sum(joints.values()) == expected_counts['joint_queries']
            and sum(surfaces.values()) == expected_counts['surface_queries'], 'Final joint/material query totals differ')
    counts = {**expected_counts, 'joint_first_surface_counts': dict(joints),
              'surface_exposure_counts': {state: surfaces[state] for state in measure.STATES},
              'recheck': 'separate ordinary-Python process from native extraction; inherited intersector, not an independent ray algorithm'}
    recheck(root, bound)
    recheck(root, checkpoint()['files'])
    package_check(HERE)
    check_imported_sources(root)
    return summary, material_plan, measurements, counts, domains
