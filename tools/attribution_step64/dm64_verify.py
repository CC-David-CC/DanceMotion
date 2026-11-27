"""Read-only checks of source, native capture, and all returned mesh measurements."""
from __future__ import annotations

from collections import Counter
import math

from dm64_common import *
from dm64_catalog import identity_rows


def verify_native_source(root, compiled, modules):
    clip, receipt = compiled
    require(read(root, SOURCE) == clip, 'Published scene differs from exact recorded composition')
    require(modules['recorded_motion'].validate_recorded_clip(clip, root) == receipt,
            'Source no longer reproduces the accepted recordings')
    imported = read(root, IMPORT)
    for key, value in receipt.items():
        require(imported.get(key) == value, 'Import receipt differs: ' + key)
    require(imported.get('scene_sha256') == sha(safe(root, SOURCE))
            and imported.get('instance_request') == REQUEST
            and imported.get('instance_request_sha256') == sha(safe(root, REQUEST)),
            'Import source/request binding differs')
    native = read(root, INSPECTION)
    prior = read(root, checkpoint()['base_inspection'])
    require(native.get('status') == 'INSPECTION_SCENE_VERIFIED'
            and native.get('verified_after_native_file_reopen') is True,
            'New native scene was not verified after reopening')
    require(native.get('source_manifest') == SOURCE
            and native.get('source_sha256') == sha(safe(root, SOURCE))
            and native.get('blend_file') == BLEND and native.get('blend_sha256') == sha(safe(root, BLEND)),
            'Native source/file binding differs')
    require(native.get('fps') == 100 and native.get('source_samples') == 1401
            and native.get('person_count') == 3 and native.get('person_states_checked') == 4203,
            'Full three-person native readback coverage missing')
    require(native.get('blender_version') == prior['blender_version'] == '5.0.1', 'Blender version changed')
    require(native.get('fixed_camera_count') == 4 and native.get('fixed_cameras') == prior['fixed_cameras'],
            'The accepted four fixed cameras changed')
    require(native.get('sample_geometry_tolerance_m') == 1e-6, 'Native geometry tolerance changed')
    modules['capture_core'].check_geometry_audit(native['geometry_audit'], 4203)
    require(native.get('recorded_motion') == receipt, 'Native source provenance differs')
    require(native.get('inspection_move_other_object_transforms_unchanged') is True,
            'Inspector independence check missing')
    room = native.get('box_stage', {}).get('native_checks', {})
    require(room.get('status') == 'BOX_STAGE_NATIVE_VERIFIED'
            and room.get('perspective_projection_checks') == 4203 * 32 * 4,
            'Native full-recording projection coverage missing')
    require(room.get('projection_tolerance_px') == .002
            and 0 <= room['maximum_projection_error_px'] <= .002, 'Native camera projection audit failed')
    return native


def verify_capture(root, modules):
    core, d = modules['capture_core'], design()
    bundle = core.bind_inputs(root, INSPECTION, schedule_file=SCHEDULE)
    ann = read(root, ANNOTATION)
    checked = core.verify_annotations(root, ann, bundle)
    report = read(root, 'data/' + CAPTURE + '/report.json')
    for key, value in checked.items():
        require(report.get(key) == value, 'Capture report differs: ' + key)
    require(report.get('annotations_sha256') == sha(safe(root, ANNOTATION)), 'Capture annotation hash differs')
    require(ann['camera_order'] == d['fixed_camera_order'] and checked['people'] == 3
            and checked['images'] == 12 and checked['unique_3d_joint_positions'] == 288
            and checked['source_frames'] == d['source_frames']
            and checked['image_joint_projection_checks'] == 1152, 'Capture grid differs from the plan')
    require(checked['capture_schedule']['presentation_fps'] is None,
            'Three sparse instants must not be called continuous video evidence')
    require(ann['simulation_steps_performed'] == 0 and ann['animation_rebuilt'] is False
            and ann['native_scene_saved'] is False, 'Capture changed the saved source animation')
    preview = core.preview_html(ann)
    require(ann['preview'] == {'path': 'renders/' + CAPTURE + '/index.html', 'sha256': digest(preview)}
            and safe(root, ann['preview']['path']).read_bytes() == preview, 'Capture preview binding differs')
    return ann, checked


def check_materials(material, evidence):
    expected = {'alpha': 1., 'transmission': 0., 'backface_culling': False,
                'surface': 'one_active_principled', 'volume': False, 'displacement': False}
    names = []
    require(len(material['materials']) == material['fingerprint']['materials'], 'Missing material profile')
    for row in material['materials']:
        require(set(row) == set(expected) | {'name'}
                and {k: v for k, v in row.items() if k != 'name'} == expected,
                'Unsupported optical material')
        names.append(row['name'])
    used = {name for row in evidence['objects'] if row['metadata']['type'] == 'MESH'
            for name in row['metadata']['material_names']}
    require(len(names) == len(set(names)) and set(names) == used, 'Opaque profile does not cover every rendered material')


def verify_measurements(root, source, ann, modules):
    d, core, g, measure = design(), modules['capture_core'], modules['dm54_geometry'], modules['dm59_measure']
    summary = read(root, WORK + '/measurements.json')
    require(summary['schema'] == 'dancemotion.step64.native_measurement.v1'
            and summary['status'] == 'THREE_PERSON_NATIVE_EVIDENCE_WRITTEN', 'Incomplete native measurement')
    require(summary['blender_version'] == '5.0.1' and summary['semantics'] == measure.SEMANTICS,
            'Measurement engine/semantics changed')
    require(summary['new_rgb_images_in_measurement_pass'] == summary['simulation_steps'] == 0
            and summary['animation_rebuilt'] is False and summary['native_scene_saved'] is False
            and summary['learned_inference'] is False, 'Incorrect measurement scope')
    require(summary['source_frames'] == d['source_frames']
            and [s['source_frame'] for s in summary['samples']] == d['source_frames'],
            'Missing or duplicate native sample')
    require(type(summary['elapsed_seconds']) in (int, float)
            and math.isfinite(summary['elapsed_seconds']) and summary['elapsed_seconds'] >= 0,
            'Invalid native measurement time')
    bundle = core.bind_inputs(root, INSPECTION, schedule_file=SCHEDULE)
    expected_bound = {**bundle['input_sha256'], ANNOTATION: sha(safe(root, ANNOTATION)),
                      WORK + '/plan.json': sha(safe(root, WORK + '/plan.json'))}
    require(summary['input_sha256'] == expected_bound, 'Detached native measurement input binding')
    recheck(root, expected_bound)
    for name, key in (('surface_plan.json', 'surface_plan_sha256'), ('native_controls.json', 'native_controls_sha256')):
        require(sha(root / WORK / name) == summary[key], 'Native evidence hash changed: ' + name)
    modules['dm59_verify'].check_controls(read(root, WORK + '/native_controls.json'))
    room = summary['room']
    require(room['status'] == 'BOX_STAGE_NATIVE_VERIFIED' and room['room_surfaces_checked'] == 6
            and room['perspective_projection_checks'] == 1152 and room['projection_tolerance_px'] == .002
            and 0 <= room['maximum_projection_error_px'] <= .002, 'Native selected-room audit incomplete')
    ids = [p['id'] for p in source['frames'][0]['people']]
    capsules = modules['surface_geometry'].body_capsules(modules['kinematics'].make_dancer())
    registry = g.registry_for(ids, capsules, source['stage'])
    require(summary['registry'] == registry, 'Three-person mesh registry changed')
    rows = identity_rows(source, ann, modules)
    frames = {r['truth']['source_frame']: r for r in rows['frames']}
    surface_plan = read(root, WORK + '/surface_plan.json')
    require(surface_plan['surface_endpoint_tolerance_m'] == measure.SURFACE_TOLERANCE_M == 1e-7,
            'Surface endpoint tolerance changed')
    counts, joints = Counter(), Counter()
    materials = None
    measurements = {}
    for number, sample in enumerate(summary['samples'], 1):
        f = sample['source_frame']
        frame = frames[f]
        require(sample['mesh_file'] == f'{WORK}/meshes_{f:06d}.json.gz'
                and sample['evidence_file'] == f'{WORK}/evidence_{f:06d}.json', 'Unexpected measurement location')
        for key in ('mesh', 'evidence'):
            require(sha(safe(root, sample[key + '_file'])) == sample[key + '_sha256'], 'Changed measurement file')
        evidence = modules['dm59_common'].load_mesh(safe(root, sample['mesh_file']))
        require(sample['source_frame'] == evidence['source_frame'] == frame['truth']['source_frame']
                and evidence['subframe'] == 0. and sample['time_seconds'] == frame['truth']['time_seconds']
                and sample['world_sample_id'] == frame['world_id'], 'Mesh time/world identity changed')
        snap = g.snapshot_from_evidence(evidence)
        require(snap == sample['snapshot_before'] == sample['snapshot_after'], 'Copied mesh snapshot changed')
        for view in frame['views']:
            witness = view['image']['native_witness']
            require(snap['sha256'] == witness['scene_snapshot_before'] == witness['scene_snapshot_after'],
                    'Mesh differs from a captured camera image')
            require(snap['cameras'][view['camera_id']] == view['camera']['native_signature'],
                    'Mesh camera calibration differs')
        require(evidence['registry'] == registry and sample['geometry_audit']['source_frame'] == f,
                'Native actor audit or registry differs')
        core.check_geometry_audit(sample['geometry_audit']['geometry'], 3)
        check_materials(sample['opaque_materials'], evidence)
        if materials is None:
            materials = sample['opaque_materials']
        require(sample['opaque_materials'] == materials, 'Material profile changed across sampled time')
        g.world_geometry(evidence, registry)
        if number == 1:
            require(measure.surface_plan(evidence, registry) == surface_plan, 'Fresh material plan is not reproducible')
        expected = measure.measure_frame(frame, frame['views'], evidence, surface_plan, modules)
        actual = read(root, sample['evidence_file'])
        g.close_records(actual, expected)
        require(set(actual['views']) == {v['id'] for v in frame['views']}, 'Evidence camera grid differs')
        for view in actual['views'].values():
            require(len(view['joint_queries']) == 96 and len(view['surface_samples']) == 1242,
                    'Incomplete per-camera query inventory')
            joints.update(q['surface']['classification'] for q in view['joint_queries'])
            counts.update(r['state'] for r in view['surface_samples'].values())
        measurements[f] = actual
        print(f'STEP64_SEPARATE_PROCESS_RAY_RECHECK {number}/3 frame={f} views=4', flush=True)
    require(len(surface_plan['samples']) == 1242 and sum(joints.values()) == 1152
            and sum(counts.values()) == 14904, 'Final measurement inventory differs')
    require(Counter(s['owner_id'] for s in surface_plan['samples'].values())
            == Counter({'dancer_001': 414, 'dancer_002': 414, 'dancer_003': 414}),
            'A dancer is missing persistent samples')
    return summary, surface_plan, measurements, {
        'world_timestamps': 3, 'people': 3, 'images': 12,
        'timestamped_joint_targets': 288, 'joint_projections': 1152, 'joint_queries': 1152,
        'persistent_surface_samples': 1242, 'surface_queries': 14904,
        'joint_first_surface_counts': dict(joints),
        'surface_exposure_counts': {state: counts[state] for state in measure.STATES},
        'fresh_native_mesh_snapshots': 3,
        'recheck': 'separate standard-Python process from native extraction; inherited intersector, not an independent ray implementation'}
