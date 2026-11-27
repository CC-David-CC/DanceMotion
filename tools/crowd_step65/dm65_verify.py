"""Verify the two captures and recompute measurements through inherited APIs.

All views reference one accepted ten-person source. The ray recheck uses the
same inherited intersector in a separate ordinary-Python process, not a new
intersection algorithm or a fresh native execution.
"""
from __future__ import annotations

from collections import Counter
import math

from dm65_common import *
from dm65_catalog import identity_rows


def scope(source):
    d = design()
    require(d['source_frames'] == list(FRAMES) and len(FRAMES) == 5,
            'Step65 requires its five frozen original sample frames')
    require(len(d['actor_ids']) == len(set(d['actor_ids'])) == 10,
            'Step65 requires ten declared actor instances')
    require(len(d['camera_order']) == 5 and len(set(d['camera_order'])) == 5
            and set(d['camera_order']) == set(FIXED) | {CAMERA}, 'Step65 camera inventory changed')
    required_counts = {'people': 10, 'world_timestamps': 5, 'new_fixed_rgb_images': 20,
                       'new_moving_rgb_images': 5, 'new_native_rgb_images': 25,
                       'joint_targets_per_world_timestamp': 320, 'timestamped_joint_targets': 1600,
                       'joint_projections_and_queries': 8000, 'persistent_surface_samples': 4140,
                       'surface_queries': 103500, 'native_mesh_snapshots': 5,
                       'person_states_in_full_recording': 14010}
    require(d['expected_counts'] == required_counts, 'Frozen expected experiment counts changed')
    require(source['fps'] == 100 and len(source['frames']) == 1401,
            'Accepted source clock or full clip changed')
    for f in FRAMES:
        frame = source['frames'][f - 1]
        require(frame['frame'] == f and [p['id'] for p in frame['people']] == d['actor_ids'],
                'Selected source frame or complete ten-person identity changed')
    return d


def verified_capture_state(root, modules):
    """Return captures, verified reports and bound bundles without rendering."""
    core = modules['capture_core']
    d = scope(read(root, SOURCE))
    captures, reports, bundles = [], [], []
    specs = ((FIXED_ANNOTATION, FIXED_CAPTURE, FIXED_SCHEDULE, list(FIXED), None),
             (MOVING_ANNOTATION, MOVING_CAPTURE, MOVING_SCHEDULE, [CAMERA], REQUEST))
    for annotation_path, name, schedule_file, cameras, camera_request in specs:
        bundle = core.bind_inputs(root, INSPECTION, schedule_file=schedule_file,
                                  camera_request_file=camera_request)
        ann = read(root, annotation_path)
        checked = core.verify_annotations(root, ann, bundle)
        saved = read(root, 'data/' + name + '/report.json')
        for key, value in checked.items():
            require(saved.get(key) == value, 'Capture report differs: ' + name + '/' + key)
        require(saved.get('annotations_sha256') == sha(safe(root, annotation_path)),
                'Capture report annotation binding differs: ' + name)
        require(ann['source_manifest'] == SOURCE and ann['inspection_report'] == INSPECTION
                and ann['blend_file'] == BLEND and ann['selected_source_frames'] == list(FRAMES)
                and ann['camera_order'] == cameras and checked['cameras'] == cameras,
                'Capture source/frame/camera inventory differs: ' + name)
        require(checked['people'] == 10 and checked['images'] == len(FRAMES) * len(cameras)
                and checked['unique_3d_joint_positions'] == len(FRAMES) * 10 * 32
                and checked['image_joint_projection_checks'] == len(FRAMES) * len(cameras) * 10 * 32,
                'Capture target/projection inventory differs: ' + name)
        require(ann['capture_schedule']['presentation_fps'] is None
                and ann['simulation_steps_performed'] == 0 and ann['animation_rebuilt'] is False
                and ann['native_scene_saved'] is False, 'Capture changed source or invented video timing')
        require(ann['schedule_file'] == schedule_file and len(ann['joint_names']) == 32,
                'Capture work request or joint inventory changed')
        if camera_request is None:
            require('camera_samples' not in ann, 'Fixed capture became a sampled-camera capture')
        else:
            require(ann['camera_request_file'] == REQUEST
                    and ann['camera_request']['schema'] == modules['capture_cameras'].DOMAIN_SCHEMA
                    and ann['camera_request']['framing_requirements'] == {},
                    'The explicit partial-framing camera request changed')
            require(ann['camera_request']['baseline_annotations'] == FIXED_ANNOTATION
                    and ann['camera_request']['baseline_annotations_sha256'] == sha(safe(root, FIXED_ANNOTATION)),
                    'Moving capture is detached from these exact fixed images')
        preview = core.preview_html(ann)
        require(ann['preview'] == {'path': 'renders/' + name + '/index.html', 'sha256': digest(preview)}
                and safe(root, ann['preview']['path']).read_bytes() == preview,
                'Capture preview binding differs: ' + name)
        captures.append({'annotation_path': annotation_path, 'annotations': ann})
        reports.append(checked)
        bundles.append(bundle)
    fixed, moving = (entry['annotations'] for entry in captures)
    require(fixed['frames'] == moving['frames']
            and fixed['recording_instances'] == moving['recording_instances']
            and fixed['render_settings'] == moving['render_settings'],
            'Two capture passes changed world targets, recording provenance or appearance')
    rows = identity_rows(read(root, SOURCE), captures, modules)
    require(rows['camera_ids'] == sorted(d['camera_order']) and len(rows['frames']) == 5,
            'Joined capture identity inventory differs')
    return captures, reports, bundles


def verify_capture(root, modules):
    captures, reports, _ = verified_capture_state(root, modules)
    return captures, reports


def measurement_input_bindings(root, captures):
    """Freeze real annotation inputs and their original files, with no new path."""
    require([entry['annotation_path'] for entry in captures] == [FIXED_ANNOTATION, MOVING_ANNOTATION],
            'Unexpected capture partition')
    result = {}
    for entry in captures:
        path, ann = entry['annotation_path'], entry['annotations']
        require(read(root, path) == ann, 'Capture metadata differs from saved bytes: ' + path)
        for relative, h in ann['input_sha256'].items():
            require(relative not in result or result[relative] == h, 'Conflicting capture input binding: ' + relative)
            result[relative] = h
        h = sha(safe(root, path))
        require(path not in result or result[path] == h, 'Conflicting annotation binding: ' + path)
        result[path] = h
    result[WORK + '/plan.json'] = sha(safe(root, WORK + '/plan.json'))
    for relative in (SOURCE, INSPECTION, BLEND, FIXED_SCHEDULE, MOVING_SCHEDULE, REQUEST):
        require(relative in result, 'Missing native measurement input binding: ' + relative)
    return result


def check_capture_geometry(frame, snapshot, material):
    """Bind one original copied scene to fixed and added-camera image evidence."""
    views = frame['views']
    names = [view['camera_id'] for view in views]
    require(len(names) == len(set(names)) == 5 and set(names) == set(FIXED) | {CAMERA},
            'Wrong frame camera inventory')
    require(set(snapshot['cameras']) == set(FIXED) | {'inspection_camera'},
            'Measurement must copy the original camera inventory without adding another camera')
    for view in views:
        name, witness = view['camera_id'], view['image']['native_witness']
        require(witness['source_frame'] == frame['truth']['source_frame'] and witness['active_camera'] == name,
                'Image/native sample identity changed')
        require(view['camera']['native_signature'] == witness['camera_signature'],
                'Measured camera differs from captured native camera')
        if name in FIXED:
            require(witness['scene_snapshot_before'] == witness['scene_snapshot_after'] == snapshot['sha256'],
                    'Original copied mesh differs from fixed RGB geometry')
            require(view['camera']['native_signature'] == snapshot['cameras'][name],
                    'Original fixed camera calibration changed')
        else:
            require(witness['original_snapshot_before'] == witness['original_snapshot_after'] == snapshot,
                    'Original copied mesh differs from moving RGB geometry')
            require(witness['materials_before'] == witness['materials_after'] == material['fingerprint'],
                    'Moving image and copied native scene materials differ')


def frame_native_reference(frame):
    """Adapt actual moving-capture provenance for the existing Step59 checker."""
    moving = [view for view in frame['views'] if view['camera_id'] == CAMERA]
    require(len(moving) == 1, 'Missing or duplicated moving camera')
    witness = moving[0]['image']['native_witness']
    return {**frame, 'native': {'original_snapshot': witness['original_snapshot_before'],
                               'materials': witness['materials_before']}}


def check_camera_domains(domains, experiment):
    """Check complete measurement coverage and the retained fixed framing gate.

    The existing fixed-camera framing constraint should imply full mesh domains.
    Moving-camera relations are measured outcomes, without a required histogram.
    """
    require(set(domains) == set(experiment['camera_order']), 'Camera-domain camera inventory differs')
    actor_ids = set(experiment['actor_ids'])
    actor_relations = {'full', 'partial', 'outside', 'boundary_only'}
    for camera, value in domains.items():
        require(value['schema'] == 'dancemotion.actor_frustum_measurement.v1'
                and set(value['actors']) == actor_ids, 'Camera-domain actor inventory or schema differs')
        require(value['relation'] in {'full', 'partial', 'outside'}
                and type(value['body_geometry_in_view']) is bool
                and all(actor['relation'] in actor_relations for actor in value['actors'].values()),
                'Unknown measured camera-domain relation')
        if camera in FIXED:
            require(value['relation'] == 'full' and value['body_geometry_in_view'] is True
                    and all(actor['relation'] == 'full' for actor in value['actors'].values()),
                    'Retained fixed-camera framing gate disagrees with measured mesh domains: ' + camera)


def record_counts(frame, record, surface_plan, states):
    """Count exact complete per-view inventories; interpretation stays inherited."""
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
                'Joint measurements dropped or duplicated a complete target')
        require(set(measured['surface_samples']) == set(surface_plan['samples']),
                'Persistent material sample inventory differs')
        require(all(item['state'] in states for item in measured['surface_samples'].values()),
                'Unknown measured surface state')
        joints.update(query['surface']['classification'] for query in measured['joint_queries'])
        surfaces.update(item['state'] for item in measured['surface_samples'].values())
    return joints, surfaces


def verify_measurements(root, source, captures, modules):
    d = scope(source)
    core, g, measure = (modules[name] for name in ('capture_core', 'dm54_geometry', 'dm59_measure'))
    summary = read(root, WORK + '/measurements.json')
    require(summary['schema'] == 'dancemotion.step65.native_measurement.v1'
            and summary['status'] == 'TEN_PERSON_NATIVE_EVIDENCE_WRITTEN', 'Incomplete ten-person native measurement')
    require(summary['blender_version'] == '5.0.1' and summary['semantics'] == measure.SEMANTICS,
            'Measurement engine qualification or semantics changed')
    require(summary['new_rgb_images_in_measurement_pass'] == summary['simulation_steps'] == 0
            and summary['animation_rebuilt'] is False and summary['native_scene_saved'] is False
            and summary['measurement_added_camera_objects'] == 0 and summary['learned_inference'] is False,
            'Native measurement changed its scope')
    require(summary['source_frames'] == list(FRAMES)
            and [sample['source_frame'] for sample in summary['samples']] == list(FRAMES),
            'Missing or duplicated native sample')
    require(type(summary['elapsed_seconds']) in (int, float) and math.isfinite(summary['elapsed_seconds'])
            and summary['elapsed_seconds'] >= 0, 'Invalid native measurement duration')
    bound = measurement_input_bindings(root, captures)
    require(summary['input_sha256'] == bound, 'Native measurement input binding differs')
    recheck(root, bound)
    for name, key in (('surface_plan.json', 'surface_plan_sha256'), ('native_controls.json', 'native_controls_sha256')):
        require(sha(safe(root, WORK + '/' + name)) == summary[key], 'Native evidence hash differs: ' + name)
    modules['dm59_verify'].check_controls(read(root, WORK + '/native_controls.json'))
    room = summary['room']
    require(room['status'] == 'BOX_STAGE_NATIVE_VERIFIED' and room['room_surfaces_checked'] == 6
            and room['perspective_projection_checks'] == 5 * 10 * 32 * 4
            and room['projection_tolerance_px'] == .002
            and 0 <= room['maximum_projection_error_px'] <= .002,
            'Native original-room/four-fixed-camera audit incomplete')
    capsules = modules['surface_geometry'].body_capsules(modules['kinematics'].make_dancer())
    registry = g.registry_for(d['actor_ids'], capsules, source['stage'])
    require(summary['registry'] == registry, 'Ten-person mesh registry changed')
    material_plan = read(root, WORK + '/surface_plan.json')
    require(material_plan['surface_endpoint_tolerance_m'] == measure.SURFACE_TOLERANCE_M == 1e-7,
            'Material endpoint tolerance changed')
    require(len(material_plan['samples']) == 4140 and Counter(s['owner_id'] for s in material_plan['samples'].values())
            == Counter({pid: 414 for pid in d['actor_ids']}), 'Complete ten-person material sample inventory changed')
    rows = identity_rows(source, captures, modules)
    frames = {row['truth']['source_frame']: row for row in rows['frames']}
    require(sorted(frames) == list(FRAMES), 'Joined world inventory differs')
    measurements, domains = {}, {}
    joints, surfaces = Counter(), Counter()
    materials = None
    for index, sample in enumerate(summary['samples'], 1):
        f, frame = sample['source_frame'], frames[sample['source_frame']]
        require(sample['mesh_file'] == f'{WORK}/meshes_{f:06d}.json.gz'
                and sample['evidence_file'] == f'{WORK}/evidence_{f:06d}.json', 'Unexpected native evidence location')
        for kind in ('mesh', 'evidence'):
            require(sha(safe(root, sample[kind + '_file'])) == sample[kind + '_sha256'], 'Native evidence file changed')
        evidence = modules['dm59_common'].load_mesh(safe(root, sample['mesh_file']))
        # Existing checker validates time/world, copied mesh coverage, actor
        # audits, optical materials and their capture fingerprint, without bpy.
        modules['dm59_verify'].check_sample(sample, evidence, frame_native_reference(frame), registry, modules)
        snapshot = g.snapshot_from_evidence(evidence)
        check_capture_geometry(frame, snapshot, sample['opaque_materials'])
        if materials is None:
            materials = sample['opaque_materials']
        require(sample['opaque_materials'] == materials, 'Opaque profile changed across sampled time')
        require(sample['lighting_audit'] == room['lighting_check'], 'Native source lighting changed across samples')
        if index == 1:
            require(measure.surface_plan(evidence, registry) == material_plan, 'Fresh material plan is not reproducible')
        geometry = g.world_geometry(evidence, registry)
        domain = {view['camera_id']: modules['dm62_domain'].measure_domain(geometry, view['camera']) for view in frame['views']}
        check_camera_domains(domain, d)
        g.close_records(sample['camera_domains'], domain)
        expected = measure.measure_frame(frame, frame['views'], evidence, material_plan, modules)
        actual = read(root, sample['evidence_file'])
        g.close_records(actual, expected)
        joint_counts, surface_counts = record_counts(frame, actual, material_plan, measure.STATES)
        joints.update(joint_counts)
        surfaces.update(surface_counts)
        measurements[f], domains[f] = actual, domain
        print(f'STEP65_SEPARATE_PROCESS_RAY_RECHECK {index}/{len(FRAMES)} frame={f} views=5', flush=True)
    require(sum(joints.values()) == 8000 and sum(surfaces.values()) == 103500,
            'Final joint/material query totals differ')
    counts = {'world_timestamps': 5, 'people': 10, 'images': 25, 'fixed_images': 20, 'moving_images': 5,
              'timestamped_joint_targets': 1600, 'joint_projections': 8000, 'joint_queries': 8000,
              'persistent_surface_samples': 4140, 'surface_queries': 103500, 'fresh_native_mesh_snapshots': 5,
              'original_fixed_room_projection_checks': 6400,
              'joint_first_surface_counts': dict(joints),
              'surface_exposure_counts': {state: surfaces[state] for state in measure.STATES},
              'recheck': 'separate ordinary-Python process from native extraction; inherited intersector, not an independent ray algorithm'}
    recheck(root, bound)
    return summary, material_plan, measurements, counts, domains
