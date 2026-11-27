#!/usr/bin/env python3
"""Step63: select and capture a bounded one-dancer atlas of accepted motion.

Run from the existing DanceMotion project. All new outputs are create-only.
The established recorded-instance importer, native inspector, camera capture,
and capture verifier remain the only scene and image production path.
"""
from __future__ import annotations

import argparse
import copy
import importlib
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

from dm63_io import (create_return, digest, encoded, package_check, publish,
                     read, recheck, require, safe, sha, strict_json)
from dm63_selection import select_pose_atlas
from dm63_review import review_html

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
WORK = 'data/pose_step63'
VIEW = 'renders/pose_step63'
RETURN = 'data/pose_step63_return.zip'
FAILURE_RETURN = 'data/pose_step63_failure_return.zip'
STATUS = 'SINGLE_DANCER_POSE_ATLAS_VERIFIED'
LIMITATIONS = [
    'Six original samples from each of two existing performances; no new physical movement.',
    'Root-relative joint-distance selection describes these recordings only, not all dance poses.',
    'Sparse stills are not a uniformly sampled video or evidence of continuous-time contact.',
    'All derivatives retain the same parent experiment lineage; there is no independent held-out motion split.',
    'Projection checks do not detect joints from pixels or measure anatomical visibility.',
    'No new obstruction, learned identity, tracking, camera estimation, fusion, or training result.',
    'Native Blender execution, user visual inspection, and independent return review are separate evidence.',
    'Removing the other actor is a new optical fixture; accepted source motion and placements are retained.',
]


def case_paths(name):
    require(name in ('left', 'right'), 'Unknown bounded atlas case')
    stem = 'physics_step63_' + name
    return {'request': WORK + '/' + name + '_instances.json',
            'coverage': WORK + '/' + name + '_coverage.json',
            'schedule': WORK + '/' + name + '_capture_work.json',
            'source': 'data/' + stem + '.json',
            'import': 'data/' + stem + '_import_report.json',
            'inspection': 'data/' + stem + '_inspection_report.json',
            'blend': 'scenes/' + stem + '_inspection.blend',
            'capture': 'capture_step63_' + name + '_atlas'}


def guard_outputs(root):
    paths = [WORK, VIEW, RETURN, FAILURE_RETURN]
    for name in ('left', 'right'):
        p = case_paths(name)
        paths += [p['source'], p['import'], p['inspection'], p['blend'],
                  'data/' + p['capture'], 'renders/' + p['capture']]
    for relative in paths:
        require(not safe(root, relative, exists=False).exists(),
                'Step63 output already exists; it is preserved: ' + relative
                + '. Return the existing completion/failure ZIP instead of rerunning.')


def bind_modules(root):
    expected = {'recorded_motion': 'src/recorded_motion.py',
                'capture_core': 'tools/capture_step40/capture_core.py',
                'capture_schedule': 'tools/capture_step40/capture_schedule.py'}
    for name, relative in expected.items():
        if name in sys.modules:
            require(Path(sys.modules[name].__file__).resolve() == safe(root, relative),
                    'Foreign imported module: ' + name)
    for relative in ('tools/capture_step40', 'src'):
        directory = str(root / relative)
        if directory not in sys.path:
            sys.path.insert(0, directory)
    result = {name: importlib.import_module(name) for name in expected}
    for name, module in result.items():
        require(Path(module.__file__).resolve() == safe(root, expected[name]), 'Wrong runtime module: ' + name)
    return result


def check_imported_sources(root, checkpoint):
    for relative in checkpoint['files']:
        if not relative.endswith('.py') or not relative.startswith(('src/', 'tools/capture_step40/')):
            continue
        name = Path(relative).stem
        if name in sys.modules:
            require(Path(sys.modules[name].__file__).resolve() == safe(root, relative),
                    'Foreign dependency module: ' + name)


def build_plan(root, checkpoint, modules):
    """Derive singleton fixtures from the accepted instances without pose edits."""
    rm, core = modules['recorded_motion'], modules['capture_core']
    base = read(root, checkpoint['base_source'])
    rm.validate_recorded_clip(base, root)
    request = rm.request_from_motion(base['motion'])
    require(base['fps'] == 100 and len(base['frames']) == 1401, 'Unexpected accepted source clock')
    require({entry['id'] for entry in request['instances']} == {'dancer_001', 'dancer_002'},
            'The accepted two-dancer fixture changed')
    source_report = read(root, checkpoint['source_report'])
    require(source_report.get('outcome', {}).get('passed') is True
            and source_report.get('motion_status') == 'BOUNDED_WHOLE_BODY_COORDINATION_ESTABLISHED',
            'Accepted source motion report required')
    cases, compiled = [], {}
    for declaration in checkpoint['cases']:
        name, person_id = declaration['name'], declaration['person_id']
        entry = next(row for row in request['instances'] if row['id'] == person_id)
        require(entry['trial'] == declaration['trial'] and entry['report'] == checkpoint['source_report'],
                'Source trial/identity differs from checkpoint')
        trial = next(row for row in source_report['trials'] if row['label'] == entry['trial'])
        require(trial.get('completed') is True and trial.get('motion_verdict', {}).get('passed') is True,
                'Selected performance is not accepted: ' + entry['trial'])
        singleton = {**copy.deepcopy(request), 'instances': [copy.deepcopy(entry)]}
        clip, receipt = rm.compile_instances(root, singleton)
        require(clip['stage'] == base['stage'] and len(clip['frames']) == len(base['frames']),
                'Singleton composition changed the stage or recording length')
        samples, root_positions = [], []
        print('STEP63_MEASURE_ORIGINAL_POSES ' + name + ' samples=' + str(len(clip['frames'])), flush=True)
        for frame, original in zip(clip['frames'], base['frames']):
            person = next(value for value in original['people'] if value['id'] == person_id)
            require(frame['frame'] == original['frame'] and frame['time_seconds'] == original['time_seconds']
                    and frame['people'] == [person], 'Singleton changed the accepted actor state')
            truth = core.frame_truth(frame, clip['fps'])['people'][0]
            joints = truth['joints_world_m']
            require(len(joints) == 32 and 'pelvis' in joints, 'Expected all 32 canonical joints')
            center = joints['pelvis']
            samples.append({'source_frame': frame['frame'], 'time_seconds': frame['time_seconds'],
                            'joints_root_relative_m': {
                                joint: [point[axis] - center[axis] for axis in range(3)]
                                for joint, point in joints.items()}})
            root_positions.append(person['root_position'])
        atlas = select_pose_atlas(samples, count=checkpoint['selected_count_per_case'])
        paths = case_paths(name)
        recording_id = clip['motion']['instances'][0]['recording_id']
        recording = clip['motion']['recordings'][recording_id]
        cases.append({**declaration, 'paths': paths, 'instances_request': singleton,
                      'source_sample_count': len(clip['frames']),
                      'source_span_seconds': clip['frames'][-1]['time_seconds'] - clip['frames'][0]['time_seconds'],
                      'selected_source_frames': atlas['selected_source_frames'],
                      'selected_timestamps_seconds': [clip['frames'][frame - 1]['time_seconds']
                                                      for frame in atlas['selected_source_frames']],
                      'expected_images': len(atlas['selected_source_frames']) * len(checkpoint['camera_order']),
                      'recording_id': recording_id, 'recording': recording,
                      'parent_experiment_sha256': sha(safe(root, checkpoint['source_report'])),
                      'split_assignment': 'unassigned',
                      'translation_xy_m': entry['translation_xy_m'],
                      'world_root_range_m': [max(p[a] for p in root_positions) - min(p[a] for p in root_positions)
                                             for a in range(3)],
                      'atlas': atlas})
        compiled[name] = (clip, receipt)
    return {'schema': 'dancemotion.step63.pose_atlas_plan.v1',
            'status': 'POSE_ATLAS_PLAN_CREATED', 'base_source': checkpoint['base_source'],
            'camera_order': checkpoint['camera_order'], 'cases': cases,
            'expected_images': sum(case['expected_images'] for case in cases),
            'expected_unique_timestamped_joint_targets': sum(len(case['selected_source_frames']) * 32 for case in cases),
            'expected_image_joint_projection_checks': sum(case['expected_images'] * 32 for case in cases),
            'new_simulation_steps': 0, 'source_performance_count': 2,
            'parent_experiment_count': 1, 'learned_inference': False,
            'selection_clock': 'exact original timestamps; sparse unordered-in-time diversity selection is displayed chronologically',
            'checkpoint_sha256': checkpoint['files'], 'limitations': LIMITATIONS}, compiled


def execute(root, args, log_path):
    """Stream the native program's real progress while preserving its exact log."""
    command = [str(value) for value in args]
    print('STEP63_EXECUTE ' + ' '.join(command), flush=True)
    env = dict(os.environ)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    started = time.monotonic()
    with log_path.open('xb') as log:
        process = subprocess.Popen(command, cwd=root, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            require(process.stdout is not None, 'Subprocess stdout unavailable')
            for line in iter(process.stdout.readline, b''):
                log.write(line)
                log.flush()
                print(line.decode('utf-8', errors='replace'), end='', flush=True)
            code = process.wait()
        except BaseException:
            # Own the lifecycle of this new command only. Finish stopping it
            # before the outer handler archives files it could still be writing.
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait(timeout=10)
            raise
        finally:
            if process.stdout is not None:
                process.stdout.close()
    require(code == 0, 'Command exited with code ' + str(code) + '; see ' + str(log_path))
    return {'command': command, 'returncode': code, 'elapsed_seconds': time.monotonic() - started,
            'log': log_path.relative_to(root).as_posix(), 'log_sha256': sha(log_path)}


def verify_native_case(root, case, checkpoint, compiled, modules):
    rm, core = modules['recorded_motion'], modules['capture_core']
    paths = case['paths']
    clip = read(root, paths['source'])
    expected, receipt = compiled
    require(clip == expected, 'Published singleton differs from the accepted composed recording')
    require(rm.validate_recorded_clip(clip, root) == receipt, 'Recording verification receipt differs')
    imported = read(root, paths['import'])
    for key, value in receipt.items():
        require(imported.get(key) == value, 'Import receipt differs: ' + key)
    require(imported.get('scene_sha256') == sha(safe(root, paths['source']))
            and imported.get('instance_request') == paths['request']
            and imported.get('instance_request_sha256') == sha(safe(root, paths['request'])),
            'Import source binding differs')
    native = read(root, paths['inspection'])
    prior = read(root, checkpoint['base_inspection'])
    require(native.get('status') == 'INSPECTION_SCENE_VERIFIED'
            and native.get('verified_after_native_file_reopen') is True, 'Native scene was not verified after reopening')
    require(native.get('source_manifest') == paths['source']
            and native.get('source_sha256') == sha(safe(root, paths['source']))
            and native.get('blend_file') == paths['blend']
            and native.get('blend_sha256') == sha(safe(root, paths['blend'])), 'Native source/file binding differs')
    require(native.get('fps') == 100 and native.get('source_samples') == 1401
            and native.get('person_count') == 1 and native.get('person_states_checked') == 1401,
            'Native singleton or full-recording coverage missing')
    require(native.get('blender_version') == prior['blender_version'] == '5.0.1', 'Blender version changed')
    require(native.get('fixed_camera_count') == 4 and native.get('fixed_cameras') == prior['fixed_cameras'],
            'Fixed cameras changed; no automatic camera fitting is allowed')
    require(native.get('sample_geometry_tolerance_m') == 1e-6, 'Native geometry tolerance changed')
    core.check_geometry_audit(native['geometry_audit'], 1401)
    require(native.get('recorded_motion') == receipt, 'Native provenance differs')
    require(native.get('inspection_move_other_object_transforms_unchanged') is True,
            'Inspector camera independence missing')
    room = native.get('box_stage', {}).get('native_checks', {})
    require(room.get('status') == 'BOX_STAGE_NATIVE_VERIFIED'
            and room.get('perspective_projection_checks') == 1401 * 32 * 4,
            'Native full-recording projection coverage missing')
    require(room.get('projection_tolerance_px') == .002
            and 0 <= room['maximum_projection_error_px'] <= .002, 'Native camera projection audit failed')
    return native


def verify_capture(root, case, modules):
    core = modules['capture_core']
    paths = case['paths']
    bundle = core.bind_inputs(root, paths['inspection'], schedule_file=paths['schedule'])
    annotation = read(root, 'data/' + paths['capture'] + '/annotations.json')
    checked = core.verify_annotations(root, annotation, bundle)
    stored = read(root, 'data/' + paths['capture'] + '/report.json')
    for key, value in checked.items():
        require(stored.get(key) == value, 'Capture report differs: ' + key)
    require(stored.get('annotations_sha256') == sha(safe(root, 'data/' + paths['capture'] + '/annotations.json')),
            'Capture annotation hash differs')
    require(checked['people'] == 1 and checked['images'] == case['expected_images']
            and checked['source_frames'] == case['selected_source_frames']
            and checked['image_joint_projection_checks'] == case['expected_images'] * 32,
            'Capture does not cover the declared singleton atlas')
    require(checked['capture_schedule']['presentation_fps'] is None,
            'Sparse pose selection must not be called a uniformly sampled video')
    require(annotation['simulation_steps_performed'] == 0 and annotation['animation_rebuilt'] is False
            and annotation['native_scene_saved'] is False, 'Capture changed the saved animation')
    expected_preview = core.preview_html(annotation)
    preview = annotation['preview']
    require(preview['path'] == 'renders/' + paths['capture'] + '/index.html'
            and preview['sha256'] == digest(expected_preview)
            and safe(root, preview['path']).read_bytes() == expected_preview, 'Capture viewer mapping differs')
    return annotation, checked


def collect_return_paths(root, plan):
    paths = {path.relative_to(root).as_posix() for folder in (WORK, VIEW)
             for path in (root / folder).rglob('*') if path.is_file()}
    for case in plan['cases']:
        p = case['paths']
        for name in ('source', 'import', 'inspection'):
            if safe(root, p[name], exists=False).is_file():
                paths.add(p[name])
        for folder in ('data/' + p['capture'], 'renders/' + p['capture']):
            base = safe(root, folder, exists=False)
            if base.is_dir():
                paths.update(path.relative_to(root).as_posix() for path in base.rglob('*') if path.is_file())
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', default='.', help='Existing DanceMotion project directory')
    args = parser.parse_args()
    root = Path(args.project).expanduser().resolve()
    require(root.is_dir() and HERE == root / 'tools/pose_step63',
            'Extract the package into PROJECT/tools/pose_step63, then run from that project')
    package_files = package_check(HERE)
    checkpoint = read(HERE, 'checkpoint.json')
    guard_outputs(root)
    # Claim only the new experiment directory. A preflight failure gets a return ZIP.
    (root / WORK).mkdir(parents=True, exist_ok=False)
    plan = {'cases': [{**declaration, 'paths': case_paths(declaration['name'])}
                      for declaration in checkpoint['cases']]}
    started = time.monotonic()
    commands = []
    try:
        print('STEP63_CHECK_ACCEPTED_INPUTS', flush=True)
        recheck(root, checkpoint['files'])
        require(read(root, 'data/framing_step62/report.json')['status'] == 'PARTIAL_EMPTY_VIEW_SMOKE_VERIFIED',
                'Completed Step62 result required')
        require(read(root, 'data/occlusion_step61/report.json')['status'] == 'CROSS_PERSON_OCCLUSION_SEQUENCE_VERIFIED',
                'Accepted Step61 evidence required')
        blender = shutil.which('blender')
        require(blender is not None, 'Blender is not on PATH; this package installs nothing')
        version = subprocess.run([blender, '--version'], check=True, capture_output=True, text=True, timeout=30)
        require(version.stdout.splitlines()[0].strip() == 'Blender 5.0.1', 'Use the accepted Blender 5.0.1')
        modules = bind_modules(root)
        modules['capture_core'].check_dependencies(root)
        plan, compiled = build_plan(root, checkpoint, modules)
        check_imported_sources(root, checkpoint)
        require(plan['expected_images'] == 48, 'Experiment image budget differs from 48')
        publish(root / WORK / 'plan.json', plan)
        print('STEP63_POSE_PLAN_CREATED images=48 source_performances=2 new_simulation_steps=0', flush=True)
        plan_hash = sha(root / WORK / 'plan.json')
        captures, cases_report = {}, []
        for case in plan['cases']:
            name, paths = case['name'], case['paths']
            publish(root / paths['request'], case['instances_request'])
            publish(root / paths['coverage'], case['atlas'])
            commands.append(execute(root, [sys.executable, '-B', 'src/recorded_motion.py',
                '--instances', paths['request'], '--output-name', Path(paths['source']).stem],
                root / WORK / (name + '_import.log')))
            commands.append(execute(root, [blender, '--factory-startup', '--disable-autoexec', '-b', '-t', '2',
                '--python-exit-code', '1', '--python', 'src/inspection_scene.py', '--', paths['source'],
                '--output-name', Path(paths['blend']).stem, '--viewport-shading', 'rendered'],
                root / WORK / (name + '_inspection.log')))
            native = verify_native_case(root, case, checkpoint, compiled[name], modules)
            schedule = {'schema': modules['capture_schedule'].WORK_REQUEST_SCHEMA,
                        'source_manifest': paths['source'], 'source_sha256': sha(safe(root, paths['source'])),
                        'source_fps': 100, 'source_frames': case['selected_source_frames'],
                        'presentation_fps': None, 'camera_order': plan['camera_order']}
            publish(root / paths['schedule'], modules['capture_schedule'].validate_request(schedule))
            commands.append(execute(root, [blender, '--factory-startup', '--disable-autoexec', '-b', '-t', '2',
                '--python-exit-code', '1', '--python', 'tools/capture_step40/capture.py', '--',
                '--project', str(root), '--inspection-report', paths['inspection'],
                '--schedule', paths['schedule'], '--output-name', paths['capture']],
                root / WORK / (name + '_capture.log')))
            commands.append(execute(root, [sys.executable, '-B', 'tools/capture_step40/verify.py',
                '--project', str(root), '--output-name', paths['capture']],
                root / WORK / (name + '_verify.log')))
            annotation, checked = verify_capture(root, case, modules)
            captures[name] = annotation
            cases_report.append({'case': name, 'person_id': case['person_id'], 'trial': case['trial'],
                                 'capture': checked, 'inspection_report': paths['inspection'],
                                 'source_frame_selection': case['selected_source_frames'],
                                 'coverage': case['atlas']['coverage'],
                                 'new_scene_sha256': native['blend_sha256']})
            print('STEP63_CASE_VERIFIED ' + name, flush=True)
        require(sha(root / WORK / 'plan.json') == plan_hash, 'Experiment plan changed during capture')
        recheck(root, checkpoint['files'])
        package_check(HERE)
        check_imported_sources(root, checkpoint)
        (root / VIEW).mkdir(parents=True, exist_ok=False)
        publish(root / VIEW / 'index.html', review_html(plan, captures))
        report = {'schema': 'dancemotion.step63.pose_atlas_verification.v1', 'status': STATUS,
                  'cases': cases_report, 'images': sum(row['capture']['images'] for row in cases_report),
                  'unique_timestamped_joint_targets': sum(row['capture']['unique_3d_joint_positions'] for row in cases_report),
                  'joint_projection_checks': sum(row['capture']['image_joint_projection_checks'] for row in cases_report),
                  'new_native_scene_files': [case['paths']['blend'] for case in plan['cases']],
                  'checkpoint_files_unchanged': True, 'runtime_sources_replaced': [],
                  'simulation_steps': 0, 'learned_inference': False, 'new_source_performances': 0,
                  'parent_experiments': 1, 'split_assignment': 'unassigned',
                  'visual_review': 'pending_for_new_step63_images', 'geometry_tolerance_m': 1e-6,
                  'projection_tolerance_px': .002, 'commands': commands,
                  'elapsed_seconds': time.monotonic() - started, 'checkpoint_sha256': checkpoint['files'],
                  'package_sha256': package_files, 'limitations': LIMITATIONS}
        require(report['images'] == 48 and report['unique_timestamped_joint_targets'] == 384
                and report['joint_projection_checks'] == 1536, 'Final atlas counts differ')
        publish(root / WORK / 'report.json', report)
        paths = collect_return_paths(root, plan)
        paths.update('tools/pose_step63/' + name for name in package_files)
        paths.add('tools/pose_step63/SHA256SUMS.json')
        archive = create_return(root, RETURN, paths, prior_files=checkpoint['files'],
                                scope='Two one-dancer pose atlases; native source readback and 48 raw RGB images. No new physics or training.')
        print(STATUS, flush=True)
        print('STEP63_RETURN_PACKAGE_CREATED ' + str(archive), flush=True)
        print('STEP63_REVIEW ' + str(root / VIEW / 'index.html'), flush=True)
        print('Next: inspect the new atlas, then return the ZIP and your observations.', flush=True)
        return 0
    except (Exception, KeyboardInterrupt) as error:
        failure = {'schema': 'dancemotion.step63.failure.v1', 'status': 'STEP63_FAILED',
                   'error_type': type(error).__name__, 'error': str(error), 'traceback': traceback.format_exc(),
                   'commands_completed': commands, 'elapsed_seconds': time.monotonic() - started,
                   'partial_outputs_preserved': True, 'automatic_retry': False,
                   'checkpoint_sha256': checkpoint['files']}
        try:
            publish(root / WORK / 'failure.json', failure)
            archive = create_return(root, FAILURE_RETURN, collect_return_paths(root, plan),
                                    prior_files=checkpoint['files'], scope='Failed Step63 attempt; no success claim.')
            print('STEP63_FAILED_RETURN_PACKAGE_CREATED ' + str(archive), flush=True)
        except Exception as packing_error:
            print('STEP63_FAILURE_EVIDENCE_DIRECTORY ' + str(root / WORK), flush=True)
            print('Failure ZIP could not be created: ' + str(packing_error), flush=True)
        print('STEP63_FAILED ' + type(error).__name__ + ': ' + str(error), file=sys.stderr, flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
