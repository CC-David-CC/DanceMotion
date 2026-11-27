"""Bind one accepted recorded world to a bounded five-camera experiment.

Rendering, camera sampling, geometry, rays, and observation delivery remain in
the accepted project modules. This file owns only the new experiment boundary.
"""
from __future__ import annotations

import copy
import importlib
from pathlib import Path
import sys

from dm65_io import *

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PACKAGE = 'tools/crowd_step65'
WORK = 'data/crowd_step65'
VIEW = 'renders/crowd_step65'
RETURN = 'data/crowd_step65_return.zip'
FAILURE_RETURN = 'data/crowd_step65_failure_return.zip'
SOURCE = 'data/physics_step52_ten.json'
INSPECTION = 'data/physics_step52_ten_inspection_report.json'
IMPORT = 'data/physics_step52_ten_import_report.json'
BLEND = 'scenes/physics_step52_ten_inspection.blend'
INSTANCE_REQUEST = 'data/step52_ten/instances.json'
FIXED_CAPTURE = 'capture_step65_fixed'
MOVING_CAPTURE = 'capture_step65_moving'
FIXED_ANNOTATION = 'data/' + FIXED_CAPTURE + '/annotations.json'
MOVING_ANNOTATION = 'data/' + MOVING_CAPTURE + '/annotations.json'
FIXED_SCHEDULE = WORK + '/fixed_schedule.json'
MOVING_SCHEDULE = WORK + '/moving_schedule.json'
REQUEST = WORK + '/camera_request.json'
FRAMES = (701, 725, 749, 773, 797)
PATH_FRAMES = tuple(range(701, 798, 4))
FIXED = ('room_NE', 'room_NW', 'room_SW', 'room_SE')
CAMERA = 'camera_occlusion_001'
STATUS = 'TEN_DANCER_TEMPORAL_CAMERA_SMOKE_VERIFIED'
CATALOG_PATHS = {'source': SOURCE, 'plan': WORK + '/surface_plan.json',
                 'measurements': WORK + '/measurements.json'}


def design():
    value = read(HERE, 'design.json')
    require(value['schema'] == 'dancemotion.step65.ten_person_temporal_design.v1', 'Wrong experiment design')
    require(value['source_frames'] == list(FRAMES) and value['path_audit_frames'] == list(PATH_FRAMES),
            'Original sample plan changed')
    require(value['fixed_camera_order'] == list(FIXED) and value['camera_order'] == [*FIXED, CAMERA],
            'Camera inventory changed')
    require(value['actor_ids'] == [f'dancer_{i:03d}' for i in range(1, 11)], 'Actor inventory changed')
    require(value['moving_camera']['id'] == CAMERA
            and value['moving_camera_request_schema'] == 'dancemotion.capture_camera_request.v2'
            and value['moving_camera_framing_requirements'] == {}, 'Moving camera domain contract changed')
    require(value['presentation_fps'] is None and value['history_limit_samples_per_stream'] == 3,
            'Sparse sampling or delivery contract changed')
    return value


def checkpoint():
    value = read(HERE, 'checkpoint.json')
    require(value['schema'] == 'dancemotion.step65.checkpoint.v1', 'Wrong checkpoint')
    return value


def guard_outputs(root):
    for rel in (WORK, VIEW, RETURN, FAILURE_RETURN, 'data/' + FIXED_CAPTURE,
                'renders/' + FIXED_CAPTURE, 'data/' + MOVING_CAPTURE, 'renders/' + MOVING_CAPTURE):
        require(not safe(root, rel, exists=False).exists(),
                'Step65 output already exists; preserve it and return its completion/failure evidence: ' + rel)


def bind_modules(root):
    root = Path(root).resolve()
    cp = checkpoint()
    # Check every scientific implementation before importing any of them.
    runtime = {rel: h for rel, h in cp['files'].items() if rel.startswith(('src/', 'tools/'))}
    recheck(root, runtime)
    for name, rel in cp['modules'].items():
        if name in sys.modules:
            require(Path(sys.modules[name].__file__).resolve() == safe(root, rel),
                    'Foreign inherited module: ' + name)
    folders = ['src', 'tools/capture_step40', 'tools/occlusion_step54',
               'tools/observations_step55', 'tools/observations_step56',
               'tools/occlusion_step59', 'tools/framing_step62']
    for folder in reversed(folders):
        if str(root / folder) not in sys.path:
            sys.path.insert(0, str(root / folder))
    modules = {name: importlib.import_module(name) for name in cp['modules']}
    check_imported_sources(root)
    modules['capture_core'].check_dependencies(root)
    return modules


def check_imported_sources(root):
    root = Path(root).resolve()
    cp = checkpoint()
    for name, rel in cp['modules'].items():
        if name in sys.modules:
            require(Path(sys.modules[name].__file__).resolve() == safe(root, rel),
                    'Wrong inherited module binding: ' + name)
    prefixes = ('src/', 'tools/capture_step40/', 'tools/occlusion_step54/',
                'tools/observations_step55/', 'tools/observations_step56/',
                'tools/occlusion_step59/', 'tools/framing_step62/')
    for module in tuple(sys.modules.values()):
        location = getattr(module, '__file__', None)
        if not location:
            continue
        try:
            rel = Path(location).resolve().relative_to(root).as_posix()
        except ValueError:
            continue
        if rel.endswith('.py') and rel.startswith(prefixes):
            require(rel in cp['files'] and sha(safe(root, rel)) == cp['files'][rel],
                    'Changed or unbound transitive implementation: ' + rel)


def validate_native_file(root):
    """Native bytes are required for execution, independently of offline planning."""
    pinned = checkpoint()['native_file']
    require(pinned['path'] == BLEND, 'Unexpected native file')
    require(sha(safe(root, BLEND)) == pinned['sha256'],
            'Accepted ten-person .blend changed; preserve it and report this result')
    return dict(pinned)


def build_plan(root, modules):
    """Reproduce source provenance and qualify geometry without native execution."""
    d, cp = design(), checkpoint()
    source = read(root, SOURCE)
    request = read(root, INSTANCE_REQUEST)
    require(request == d['instances'], 'Accepted ten-person placements changed')
    receipt = modules['recorded_motion'].validate_recorded_clip(source, root)
    require(modules['recorded_motion'].request_from_motion(source['motion']) == request,
            'Accepted recording composition no longer matches its request')
    require(source['fps'] == 100 and len(source['frames']) == 1401, 'Accepted source clock changed')
    require(all([p['id'] for p in frame['people']] == d['actor_ids'] for frame in source['frames']),
            'Persistent actor inventory changed')
    imported = read(root, IMPORT)
    require(all(imported.get(key) == value for key, value in receipt.items()), 'Import receipt changed')
    require(imported['scene_sha256'] == sha(safe(root, SOURCE))
            and imported['instance_request'] == INSTANCE_REQUEST
            and imported['instance_request_sha256'] == sha(safe(root, INSTANCE_REQUEST)),
            'Import/source binding changed')
    native = read(root, INSPECTION)
    require(native['status'] == 'INSPECTION_SCENE_VERIFIED'
            and native['verified_after_native_file_reopen'] is True
            and native['source_manifest'] == SOURCE
            and native['source_sha256'] == sha(safe(root, SOURCE))
            and native['blend_file'] == BLEND
            and native['blend_sha256'] == cp['native_file']['sha256'], 'Accepted native receipt binding changed')
    require(native['blender_version'] == '5.0.1' and native['fps'] == 100
            and native['source_samples'] == 1401 and native['person_count'] == 10
            and native['person_states_checked'] == 14010, 'Accepted native full-source coverage is incomplete')
    require(native['fixed_camera_count'] == 4
            and native['fixed_cameras'] == read(root, 'data/physics_step52_inspection_report.json')['fixed_cameras'],
            'Accepted fixed camera rig changed')
    require(native['sample_geometry_tolerance_m'] == 1e-6
            and native['inspection_move_other_object_transforms_unchanged'] is True
            and native['recorded_motion'] == receipt, 'Native source/provenance contract changed')
    modules['capture_core'].check_geometry_audit(native['geometry_audit'], 14010)
    room = native['box_stage']['native_checks']
    require(room['status'] == 'BOX_STAGE_NATIVE_VERIFIED'
            and room['perspective_projection_checks'] == 14010 * 32 * 4
            and room['projection_tolerance_px'] == .002
            and 0 <= room['maximum_projection_error_px'] <= .002, 'Accepted full-source projection evidence is incomplete')
    accepted64 = read(root, 'data/attribution_step64/report.json')
    require(accepted64['status'] == 'THREE_DANCER_ATTRIBUTION_SMOKE_VERIFIED'
            and cp['step64_visual_approval']['status'].startswith('complete'), 'Accepted Step64 review is required')
    print('STEP65_SOURCE_REPRODUCED states=14010 performances=2', flush=True)
    geometry = modules['box_stage'].measure_geometry(source)
    require(geometry['person_count'] == 10 and geometry['person_states_checked'] == 14010,
            'Full-source scene geometry inventory changed')
    # The geometry helper consumes camera definitions; capture-file references
    # are added only after the new fixed baseline actually exists.
    camera_definitions = {'schema': d['moving_camera_request_schema'], 'camera_order': [CAMERA],
                          'added_cameras': [copy.deepcopy(d['moving_camera'])],
                          'framing_requirements': copy.deepcopy(d['moving_camera_framing_requirements'])}
    path_bundle = {'clip': source, 'report': native, 'camera_request': camera_definitions}
    clearance = modules['capture_cameras'].sampled_clearance(
        path_bundle, [source['frames'][f - 1] for f in PATH_FRAMES])
    truths = [modules['capture_core'].frame_truth(source['frames'][f - 1], source['fps']) for f in FRAMES]
    require(all([p['id'] for p in t['people']] == d['actor_ids']
                and sum(len(p['joints_world_m']) for p in t['people']) == 320 for t in truths),
            'Complete selected targets changed')
    plan = {'schema': 'dancemotion.step65.plan.v1', 'design': d,
            'design_sha256': sha(HERE / 'design.json'), 'checkpoint_sha256': cp['files'],
            'native_file': cp['native_file'], 'source_receipt': receipt,
            'source_frames': list(FRAMES), 'original_timestamps_seconds': [t['time_seconds'] for t in truths],
            'full_source_geometry': geometry, 'moving_camera_sampled_clearance': clearance,
            'camera_clearance_reference_frames': list(PATH_FRAMES),
            'step64_visual_approval': cp['step64_visual_approval'],
            'source_instances': 10, 'source_performance_count': 2,
            'source_parent_experiment_count': 1, 'split_assignment': 'unassigned',
            'new_simulation_steps': 0, 'animation_rebuilt': False,
            'learned_inference': False, 'coupled_multi_person_physics': False,
            'new_native_evidence': 'pending; existing native readback is retained as provenance',
            'scope': 'Source-level saved-sample qualification. Fresh RGB, actual mesh/frustum and ray evidence follow on the user machine.'}
    return plan, source


def schedule_request(root, modules, cameras):
    require(cameras in (list(FIXED), [CAMERA]), 'Unexpected capture partition')
    return modules['capture_schedule'].validate_request({
        'schema': modules['capture_schedule'].WORK_REQUEST_SCHEMA,
        'source_manifest': SOURCE, 'source_sha256': sha(safe(root, SOURCE)),
        'source_fps': 100, 'source_frames': list(FRAMES),
        'presentation_fps': None, 'camera_order': list(cameras)})


def camera_request(root):
    d = design()
    return {'schema': d['moving_camera_request_schema'], 'source_manifest': SOURCE,
            'source_sha256': sha(safe(root, SOURCE)), 'inspection_report': INSPECTION,
            'inspection_report_sha256': sha(safe(root, INSPECTION)),
            'baseline_annotations': FIXED_ANNOTATION,
            'baseline_annotations_sha256': sha(safe(root, FIXED_ANNOTATION)),
            'camera_order': [CAMERA], 'added_cameras': [copy.deepcopy(d['moving_camera'])],
            'framing_requirements': copy.deepcopy(d['moving_camera_framing_requirements'])}


def capture_documents(root):
    return [{'annotation_path': rel, 'annotations': read(root, rel)}
            for rel in (FIXED_ANNOTATION, MOVING_ANNOTATION)]


def collect_return_paths(root):
    paths = set()
    for folder in (WORK, VIEW, 'data/' + FIXED_CAPTURE, 'renders/' + FIXED_CAPTURE,
                   'data/' + MOVING_CAPTURE, 'renders/' + MOVING_CAPTURE):
        directory = safe(root, folder, exists=False)
        if directory.is_dir():
            paths.update(p.relative_to(root).as_posix() for p in directory.rglob('*') if p.is_file())
    # Include compact accepted receipts; prior full source/RGB remain hash-referenced.
    for rel in (INSPECTION, IMPORT, INSTANCE_REQUEST, 'data/attribution_step64/report.json'):
        if safe(root, rel, exists=False).is_file():
            paths.add(rel)
    return paths
