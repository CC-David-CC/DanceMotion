"""One bounded capture plan over qualified native Step66 recordings."""
from __future__ import annotations

import copy
import importlib
import importlib.util
from pathlib import Path
import sys

from dm67_io import *

HERE = Path(__file__).resolve().parent
PACKAGE = 'tools/motion_step67'
WORK = 'data/motion_step67'
VIEW = 'renders/motion_step67'
RETURN = 'data/motion_step67_return.zip'
FAILURE_RETURN = 'data/motion_step67_failure_return.zip'
RECEIPT = 'data/step67_recording_installation.json'
SOURCE_REPORT = 'data/mujoco_step66/report.json'
PARENT_REPORT = 'data/mujoco_step50/report.json'
STAGE_SOURCE = 'data/phrase_step33.json'
BASE_INSPECTION = 'data/physics_step52_inspection_report.json'
FIXED = ('room_NE', 'room_NW', 'room_SW', 'room_SE')
MOVING = 'camera_sweep_001'
CASES = (('synchronous', 'synchronous_arms_1000hz'),
         ('cross_phase', 'cross_phase_arms_1000hz'))
STATUS = 'NEW_MOTION_FIVE_CAMERA_ATLAS_VERIFIED'


def checkpoint():
    value = read(HERE, 'checkpoint.json')
    require(value['schema'] == 'dancemotion.step67.checkpoint.v1', 'Wrong Step67 checkpoint')
    return value


def expected_files(installed):
    result = dict(checkpoint()['files'])
    for relative, row in read(HERE, 'migration.json')['files'].items():
        result[relative] = row['after'] if installed else row['before']
    return result


def case_paths(name):
    require(name in {case[0] for case in CASES}, 'Unknown Step67 motion case')
    stem = 'physics_step67_' + name
    return {
        'request': WORK + '/' + name + '_instances.json',
        'selection': WORK + '/' + name + '_selection.json',
        'fixed_schedule': WORK + '/' + name + '_fixed_work.json',
        'moving_schedule': WORK + '/' + name + '_moving_work.json',
        'camera_request': WORK + '/' + name + '_camera_request.json',
        'source': 'data/' + stem + '.json',
        'import': 'data/' + stem + '_import_report.json',
        'inspection': 'data/' + stem + '_inspection_report.json',
        'blend': 'scenes/' + stem + '_inspection.blend',
        'fixed_capture': 'capture_step67_' + name + '_fixed',
        'moving_capture': 'capture_step67_' + name + '_moving',
    }


def guard_outputs(root):
    paths = [WORK, VIEW, RETURN, FAILURE_RETURN]
    for name, _ in CASES:
        row = case_paths(name)
        paths.extend(row[k] for k in ('source', 'import', 'inspection', 'blend'))
        paths.extend(prefix + row[key] for key in ('fixed_capture', 'moving_capture')
                     for prefix in ('data/', 'renders/'))
    for relative in paths:
        require(not safe(root, relative, exists=False).exists(),
                'Step67 output exists; preserve it and return its evidence: ' + relative)


def check_imported_sources(root, files):
    root = Path(root).resolve()
    seen = {}
    for module in tuple(sys.modules.values()):
        filename = getattr(module, '__file__', None)
        if not filename:
            continue
        path = Path(filename).resolve()
        if path.suffix != '.py' or not path.is_relative_to(root):
            continue
        relative = path.relative_to(root).as_posix()
        if relative.startswith(PACKAGE + '/') or '.venv' in path.parts:
            continue
        require(relative in files and sha(safe(root, relative)) == files[relative],
                'Imported project source is undeclared or changed: ' + relative)
        seen[relative] = files[relative]
    return seen


def bind_modules(root):
    files = expected_files(True)
    recheck(root, {k: v for k, v in files.items() if k.startswith(('src/', 'tools/'))})
    folders = ('src', 'tools/capture_step40', 'tools/pose_step63',
               'tools/crowd_step65', 'tools/observations_step55', 'tools/mujoco_step66')
    for folder in reversed(folders):
        directory = str(root / folder)
        if directory not in sys.path:
            sys.path.insert(0, directory)
    wanted = {
        'recorded_motion': 'src/recorded_motion.py',
        'capture_core': 'tools/capture_step40/capture_core.py',
        'capture_cameras': 'tools/capture_step40/capture_cameras.py',
        'capture_schedule': 'tools/capture_step40/capture_schedule.py',
        'box_stage': 'src/box_stage.py',
        'dm55_io': 'tools/observations_step55/dm55_io.py',
        'dm55_adapter': 'tools/observations_step55/dm55_adapter.py',
        'dm55_catalog': 'tools/observations_step55/dm55_catalog.py',
        'dm65_catalog': 'tools/crowd_step65/dm65_catalog.py',
        'dm66_results': 'tools/mujoco_step66/dm66_results.py',
    }
    result = {}
    for name, relative in wanted.items():
        old = sys.modules.get(name)
        require(old is None or Path(old.__file__).resolve() == safe(root, relative),
                'Foreign inherited module: ' + name)
        result[name] = importlib.import_module(name)
        require(Path(result[name].__file__).resolve() == safe(root, relative), 'Wrong module: ' + name)
    relative = 'tools/pose_step63/run.py'
    name = 'dm63_workflow'
    old = sys.modules.get(name)
    require(old is None or Path(old.__file__).resolve() == safe(root, relative), 'Foreign native-verification module')
    if old is None:
        spec = importlib.util.spec_from_file_location(name, safe(root, relative))
        old = importlib.util.module_from_spec(spec)
        sys.modules[name] = old
        spec.loader.exec_module(old)
    result[name] = old
    result['capture_core'].check_dependencies(root)
    check_imported_sources(root, files)
    return result


def source_qualification(root, modules):
    source = read(root, SOURCE_REPORT)
    parent = read(root, PARENT_REPORT)
    require(source['schema'] == 'dancemotion.step66.motion_qualification_pilot.v1'
            and source['status'] == 'MOTION_QUALIFICATION_PILOT_EXECUTION_COMPLETE'
            and source['inputs_unchanged'] is True, 'Need completed, unchanged Step66 evidence')
    result = modules['dm66_results'].qualification(source['trials'], source['plan'], parent)
    require(result == source['outcome'] and result['passed'] is True
            and source['simulation_steps'] == 126000, 'Step66 qualification no longer reproduces')
    require(modules['dm66_results'].lineage(source['trials'], source['plan'], parent)
            == read(root, 'data/mujoco_step66/lineage.json'), 'Step66 lineage differs')
    require(source['parent_report_sha256'] == sha(safe(root, PARENT_REPORT)), 'Actual parent report differs')
    return source


def camera_definition(clip, base_inspection):
    """A declared world-space sweep; no actor-following or camera fitting."""
    optics = copy.deepcopy(base_inspection['fixed_cameras']['room_NE'])
    optics.pop('matrix_world')
    return {
        'id': MOVING,
        'optics': optics,
        'trajectory': {
            'schema': 'dancemotion.fixed_target_quintic_translation.v1',
            'target_m': [0., 0., 1.],
            'knots': [
                {'time_seconds': clip['frames'][0]['time_seconds'], 'location_m': [-2., -4.5, 1.3]},
                {'time_seconds': clip['frames'][-1]['time_seconds'], 'location_m': [2., -4.5, 1.3]},
            ],
        },
    }


def build_plan(root, modules):
    rm = modules['recorded_motion']
    source = source_qualification(root, modules)
    base = read(root, BASE_INSPECTION)
    expected_parent = 'experiment:' + sha(safe(root, PARENT_REPORT))
    expected_source = 'experiment:' + sha(safe(root, SOURCE_REPORT))
    cases, compiled = [], {}
    for name, label in CASES:
        trial = next(t for t in source['trials'] if t['label'] == label)
        require(trial['completed'] is True and trial['motion_verdict']['passed'] is True,
                'Selected native motion is not qualified')
        request = {'schema': rm.INSTANCE_REQUEST_SCHEMA, 'stage_source': STAGE_SOURCE,
                   'instances': [{'id': 'dancer_001', 'report': SOURCE_REPORT,
                                  'trial': label, 'translation_xy_m': [0., 0.]}]}
        clip, receipt = rm.compile_instances(root, request)
        require(clip['fps'] == 100 and len(clip['frames']) == 1401
                and receipt['person_count'] == 1, 'Original singleton recording coverage differs')
        rid = clip['motion']['instances'][0]['recording_id']
        descriptor = clip['motion']['recordings'][rid]
        raw = safe(root, descriptor['canonical_file']).read_bytes()
        original, _ = rm.read_recording(raw, trial)
        for frame, row in zip(clip['frames'], original):
            actual = copy.deepcopy(row['person'])
            actual['id'] = 'dancer_001'
            require(frame['time_seconds'] == row['time_seconds'] and frame['people'] == [actual],
                    'Untranslated singleton changed actual native state')
        selection = read(HERE, 'selection.json')[label.removesuffix('_1000hz')]
        witnesses = selection['selected_existing_frames']
        frames = [row['source_frame'] for row in witnesses]
        require(selection['source_trial'] == label and selection['canonical_sha256'] == trial['canonical_sha256']
                and trial['timestep_s'] == .001, 'Selected witnesses belong to another recording')
        require(len(frames) == 6 and frames == sorted(set(frames)) and frames[0] == 1 and frames[-1] == 1401,
                'The six original witnesses must include initial and final states')
        for witness in witnesses:
            index = witness['canonical_row_index_zero_based']
            require(index == witness['source_frame'] - 1
                    and witness['native_integration_index'] == index * 10
                    and witness['actual_native_time_s'] == original[index]['time_seconds'],
                    'Witness source index or exact stored timestamp differs')
        tokens = rm.source_lineage_tokens(clip['motion']['recordings'])
        require({expected_parent, expected_source} <= set(tokens), 'Accepted source ancestry was lost')
        moving = camera_definition(clip, base)
        camera_plan = {'schema': modules['capture_cameras'].DOMAIN_SCHEMA,
                       'camera_order': [MOVING], 'added_cameras': [moving],
                       'framing_requirements': {MOVING: .03}}
        geometric = modules['box_stage'].measure_geometry(clip)
        require(geometric['person_count'] == 1 and geometric['person_states_checked'] == 1401,
                'Full saved-sample geometry coverage differs')
        path_geometry = modules['capture_cameras'].sampled_clearance(
            {'clip': clip, 'report': base, 'camera_request': camera_plan}, clip['frames'])
        cases.append({
            'name': name, 'trial': label, 'person_id': 'dancer_001',
            'paths': case_paths(name), 'instances_request': request,
            'source_recording': descriptor,
            'selected_source_frames': frames,
            'selected_timestamps_seconds': [clip['frames'][f - 1]['time_seconds']
                                             for f in frames],
            'source_sample_count': 1401,
            'lineage_tokens': tokens, 'split_assignment': 'unassigned',
            'selection': selection, 'full_source_geometry': geometric,
            'moving_camera': moving, 'moving_camera_framing_margin': .03,
            'moving_camera_path_geometry': path_geometry,
            'expected_fixed_images': 24, 'expected_moving_images': 6,
            'expected_images': 30,
        })
        compiled[name] = (clip, receipt)
        print('STEP67_SOURCE_PLAN_VERIFIED ' + name + ' frames='
              + ','.join(map(str, frames)) + ' images=30', flush=True)
    plan = {
        'schema': 'dancemotion.step67.new_motion_atlas_plan.v1',
        'cases': cases, 'camera_order': [*FIXED, MOVING],
        'source_report': SOURCE_REPORT, 'source_report_sha256': sha(safe(root, SOURCE_REPORT)),
        'ancestor_report': PARENT_REPORT, 'ancestor_report_sha256': sha(safe(root, PARENT_REPORT)),
        'source_performances': 2, 'related_source_groups': 1,
        'split_assignment': 'unassigned', 'presentation_fps': None,
        'expected_images': 60, 'expected_unique_timestamped_joint_targets': 384,
        'expected_image_joint_projection_checks': 1920,
        'source_physical_qualification': source['motion_status'],
        'new_simulation_steps': 0, 'learned_inference': False,
        'selection_scope': 'Six frozen existing 100Hz samples per new 1kHz physical recording: initial state, measured new-configuration witness, motion phases, and final recovery. Exact frame/index/time bindings are verified; no resampling or pose edits.',
        'moving_camera_scope': 'Prescribed world-space sweep, fixed target, unchanged optics. All saved samples checked for conservative camera clearance/full-body framing; no swept-time certificate.',
        'native_capture_status': 'pending',
    }
    return plan, compiled


def capture_schedule(root, case, modules, cameras):
    require(cameras in (list(FIXED), [MOVING]), 'Unexpected capture camera partition')
    return modules['capture_schedule'].validate_request({
        'schema': modules['capture_schedule'].WORK_REQUEST_SCHEMA,
        'source_manifest': case['paths']['source'],
        'source_sha256': sha(safe(root, case['paths']['source'])),
        'source_fps': 100, 'source_frames': case['selected_source_frames'],
        'presentation_fps': None, 'camera_order': cameras,
    })


def camera_request(root, case, modules):
    paths = case['paths']
    baseline = 'data/' + paths['fixed_capture'] + '/annotations.json'
    return {
        'schema': modules['capture_cameras'].DOMAIN_SCHEMA,
        'source_manifest': paths['source'], 'source_sha256': sha(safe(root, paths['source'])),
        'inspection_report': paths['inspection'], 'inspection_report_sha256': sha(safe(root, paths['inspection'])),
        'baseline_annotations': baseline, 'baseline_annotations_sha256': sha(safe(root, baseline)),
        'camera_order': [MOVING], 'added_cameras': [copy.deepcopy(case['moving_camera'])],
        'framing_requirements': {MOVING: case['moving_camera_framing_margin']},
    }
