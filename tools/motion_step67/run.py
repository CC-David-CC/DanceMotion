#!/usr/bin/env python3
"""Capture two qualified native recordings through the existing five-camera path."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import selectors
import shutil
import signal
import subprocess
import sys
import time
import traceback

sys.dont_write_bytecode = True
from dm67_common import *
from dm67_install import current, preflight, install
from dm67_review import review_html


def execute(root, command, log_path):
    """Own one new child until exit, then publish its command/exit receipt."""
    command = [str(value) for value in command]
    print('STEP67_EXECUTE ' + ' '.join(command), flush=True)
    started = last_message = time.monotonic()
    with log_path.open('xb') as log:
        process = subprocess.Popen(command, cwd=root,
            env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'},
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True, bufsize=0)
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                while selector.get_map():
                    for key, _ in selector.select(timeout=15):
                        chunk = os.read(key.fd, 65536)
                        if not chunk:
                            selector.unregister(key.fileobj)
                            continue
                        log.write(chunk)
                        log.flush()
                        sys.stdout.buffer.write(chunk)
                        sys.stdout.buffer.flush()
                        last_message = time.monotonic()
                    if time.monotonic() - last_message >= 45:
                        print('STEP67_NATIVE_RUNNING elapsed=' + str(round(time.monotonic() - started)) + 's', flush=True)
                        last_message = time.monotonic()
            code = process.wait()
            if code != 0:
                raise subprocess.CalledProcessError(code, command)
        finally:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
            if process.stdout is not None:
                process.stdout.close()
            receipt = {'command': command, 'returncode': process.returncode,
                       'child_exit_observed': process.poll() is not None,
                       'elapsed_seconds': time.monotonic() - started,
                       'log': log_path.relative_to(root).as_posix()}
            publish(log_path.with_suffix('.process.json'), receipt)
    return receipt


def verify_capture(root, case, modules, partition):
    require(partition in ('fixed', 'moving'), 'Unknown capture partition')
    core, paths = modules['capture_core'], case['paths']
    kwargs = {'schedule_file': paths[partition + '_schedule']}
    if partition == 'moving':
        kwargs['camera_request_file'] = paths['camera_request']
    bundle = core.bind_inputs(root, paths['inspection'], **kwargs)
    capture = paths[partition + '_capture']
    relative = 'data/' + capture + '/annotations.json'
    annotations = read(root, relative)
    checked = core.verify_annotations(root, annotations, bundle)
    stored = read(root, 'data/' + capture + '/report.json')
    require(all(stored.get(k) == value for k, value in checked.items()), 'Stored capture result differs')
    require(stored['annotations_sha256'] == sha(safe(root, relative)), 'Capture annotations changed')
    wanted_cameras = list(FIXED) if partition == 'fixed' else [MOVING]
    expected = case['expected_' + partition + '_images']
    require(annotations['camera_order'] == wanted_cameras and checked['people'] == 1
            and checked['images'] == expected
            and checked['source_frames'] == case['selected_source_frames']
            and checked['image_joint_projection_checks'] == expected * 32,
            'Capture image/joint/time coverage differs')
    require(checked['capture_schedule']['presentation_fps'] is None, 'Sparse atlas cannot claim uniform video timing')
    require(annotations['simulation_steps_performed'] == 0
            and annotations['animation_rebuilt'] is False
            and annotations['native_scene_saved'] is False, 'Capture mutated the original animation')
    expected_preview = core.preview_html(annotations)
    preview = annotations['preview']
    require(preview['path'] == 'renders/' + capture + '/index.html'
            and preview['sha256'] == digest(expected_preview)
            and safe(root, preview['path']).read_bytes() == expected_preview, 'Capture overlay viewer differs')
    return {'annotation_path': relative, 'annotations': annotations}, checked


def collect_paths(root):
    paths = set()
    folders = [WORK, VIEW]
    for name, _ in CASES:
        row = case_paths(name)
        for key in ('source', 'import', 'inspection'):
            if safe(root, row[key], exists=False).is_file():
                paths.add(row[key])
        folders.extend(prefix + row[key] for key in ('fixed_capture', 'moving_capture')
                       for prefix in ('data/', 'renders/'))
    for relative in folders:
        directory = safe(root, relative, exists=False)
        if directory.is_dir():
            paths.update(path.relative_to(root).as_posix() for path in directory.rglob('*') if path.is_file())
    paths.update(PACKAGE + '/' + path.relative_to(HERE).as_posix()
                 for path in HERE.rglob('*') if path.is_file() and '__pycache__' not in path.parts)
    if safe(root, RECEIPT, exists=False).is_file():
        paths.add(RECEIPT)
        receipt = read(root, RECEIPT)
        for relative in receipt['migration']['files']:
            paths.add(relative)
            paths.add(receipt['backup_directory'] + '/' + relative)
    # Include the exact native source boundary needed for independent return review.
    paths.update((SOURCE_REPORT, PARENT_REPORT, 'data/mujoco_step50/actuated_model.xml',
                  'data/mujoco_step66/lineage.json',
                  'data/mujoco_step66/actuated_model.xml', STAGE_SOURCE))
    for _, label in CASES:
        paths.add('data/mujoco_step66/' + label + '_canonical.jsonl.gz')
    return paths


def run(root):
    raw_root = Path(root).expanduser()
    require(not raw_root.is_symlink(), 'Symlink project root refused')
    root = raw_root.resolve()
    require(root.is_dir() and HERE == root / PACKAGE, 'Run the installed Step67 ZIP inside its project')
    owned, active_command = False, None
    commands = []
    started = time.monotonic()
    try:
        package_files = package_check(HERE)
        guard_outputs(root)
        installed = current(root)
        recheck(root, expected_files(installed))
        blender = shutil.which('blender')
        require(blender is not None, 'Use the existing Blender 5.0.1 on PATH; this package installs no engine')
        version = subprocess.run([blender, '--version'], check=True, capture_output=True, text=True, timeout=30)
        require(version.stdout.splitlines()[0].strip() == 'Blender 5.0.1', 'The accepted Blender 5.0.1 is required')
        prepared = preflight(root, installed)
        install(root, prepared)
        recheck(root, expected_files(True))
        modules = bind_modules(root)
        plan, compiled = build_plan(root, modules)
        require(digest(encoded(plan)) == prepared['plan_sha256'], 'Actual project plan differs from staged preflight')
        out = root / WORK
        out.mkdir(parents=True, exist_ok=False)
        owned = True
        publish(out / 'plan.json', plan)
        publish(out / 'preflight.json', prepared)
        publish(out / 'step66_acceptance.json', read(HERE, 'evidence/step66_acceptance.json'))
        plan_hash = sha(out / 'plan.json')
        print('STEP67_PLAN_CREATED performances=2 images=60 fixed_views=4 moving_views=1 simulation_steps=0', flush=True)
        captures, case_results, joint_targets = {}, [], set()

        def call(command, log_name):
            nonlocal active_command
            active_command = [str(value) for value in command]
            commands.append(execute(root, active_command, out / log_name))
            active_command = None

        for case in plan['cases']:
            name, paths = case['name'], case['paths']
            publish(root / paths['request'], case['instances_request'])
            publish(root / paths['selection'], case['selection'])
            call([sys.executable, '-B', 'src/recorded_motion.py', '--instances', paths['request'],
                  '--output-name', Path(paths['source']).stem], name + '_import.log')
            call([blender, '--factory-startup', '--disable-autoexec', '-b', '-t', '2',
                  '--python-exit-code', '1', '--python', 'src/inspection_scene.py', '--', paths['source'],
                  '--output-name', Path(paths['blend']).stem, '--viewport-shading', 'rendered'],
                 name + '_inspection.log')
            native = modules['dm63_workflow'].verify_native_case(
                root, case, {'base_inspection': BASE_INSPECTION}, compiled[name], modules)
            documents, reports = [], {}
            for partition, cameras in (('fixed', list(FIXED)), ('moving', [MOVING])):
                publish(root / paths[partition + '_schedule'], capture_schedule(root, case, modules, cameras))
                command = [blender, '--factory-startup', '--disable-autoexec', '-b', '-t', '2',
                    '--python-exit-code', '1', '--python', 'tools/capture_step40/capture.py', '--',
                    '--project', str(root), '--inspection-report', paths['inspection'],
                    '--schedule', paths[partition + '_schedule'],
                    '--output-name', paths[partition + '_capture']]
                if partition == 'moving':
                    publish(root / paths['camera_request'], camera_request(root, case, modules))
                    command += ['--camera-request', paths['camera_request']]
                call(command, name + '_' + partition + '_capture.log')
                call([sys.executable, '-B', 'tools/capture_step40/verify.py', '--project', str(root),
                      '--output-name', paths[partition + '_capture']], name + '_' + partition + '_verify.log')
                document, report = verify_capture(root, case, modules, partition)
                documents.append(document)
                reports[partition] = report
            source = read(root, paths['source'])
            joined = modules['dm65_catalog'].identity_rows(source, documents, modules)
            require(joined['lineage_tokens'] == case['lineage_tokens']
                    and joined['camera_ids'] == sorted(plan['camera_order'])
                    and len(joined['frames']) == 6
                    and all(len(frame['views']) == 5 for frame in joined['frames']),
                    'Five-camera identity join lost an observation or source ancestry')
            for frame in joined['frames']:
                for person in frame['truth']['people']:
                    for joint in person['joints_world_m']:
                        joint_targets.add((joined['episode_id'], frame['truth']['source_frame'],
                                           person['id'], joint))
            require(sha(safe(root, paths['blend'])) == native['blend_sha256'], 'Saved animation changed during capture')
            identity_receipt = {
                'episode_id': joined['episode_id'], 'session_id': joined['session_id'],
                'lineage_tokens': joined['lineage_tokens'], 'split_assignment': 'unassigned',
                'camera_ids': joined['camera_ids'],
                'frames': [{'source_frame': frame['truth']['source_frame'],
                            'exact_time_seconds': frame['truth']['time_seconds'],
                            'world_id': frame['world_id'],
                            'views': [{'camera_id': view['camera_id'],
                                       'observation_id': view['observation_id'],
                                       'annotation_path': view['annotation_path'],
                                       'image_index': view['image_index']} for view in frame['views']]}
                           for frame in joined['frames']],
                'scope': 'Artifact identity and exact-time correspondence; no learned association, visibility measurement, or training split.',
            }
            publish(out / (name + '_capture_identity.json'), identity_receipt)
            captures[name] = [document['annotations'] for document in documents]
            case_results.append({'name': name, 'trial': case['trial'], 'captures': reports,
                                 'native_scene_sha256': native['blend_sha256'],
                                 'lineage_tokens': joined['lineage_tokens'],
                                 'selected_source_frames': case['selected_source_frames']})
            print('STEP67_CASE_VERIFIED ' + name + ' images=30', flush=True)
        require(sha(out / 'plan.json') == plan_hash, 'Frozen capture plan changed')
        recheck(root, expected_files(True))
        require(current(root) and package_check(HERE) == package_files, 'Installed source/package changed')
        loaded = check_imported_sources(root, expected_files(True))
        view = root / VIEW
        view.mkdir(parents=True, exist_ok=False)
        publish(view / 'index.html', review_html(plan, captures))
        report = {
            'schema': 'dancemotion.step67.new_motion_atlas_verification.v1', 'status': STATUS,
            'cases': case_results,
            'images': sum(capture['images'] for case in case_results for capture in case['captures'].values()),
            'joint_projection_checks': sum(capture['image_joint_projection_checks']
                                           for case in case_results for capture in case['captures'].values()),
            'unique_timestamped_joint_targets': len(joint_targets),
            'new_native_scene_files': [case['paths']['blend'] for case in plan['cases']],
            'source_report_sha256': plan['source_report_sha256'],
            'ancestor_report_sha256': plan['ancestor_report_sha256'],
            'related_source_groups': 1, 'split_assignment': 'unassigned',
            'simulation_steps': 0, 'learned_inference': False,
            'training_data_approved': False, 'visual_review': 'pending_for_new_step67_images',
            'checkpoint_files_unchanged_after_declared_migration': True,
            'runtime_sources_replaced': sorted(read(HERE, 'migration.json')['files']),
            'scientific_source_sha256': loaded, 'checkpoint_sha256': expected_files(True),
            'package_sha256': package_files, 'commands': commands,
            'elapsed_seconds': time.monotonic() - started,
            'limitations': [
                'Six original samples per performance, not continuous video or exhaustive pose coverage.',
                'Canonical animation and native geometry are checked across all 1,401 saved samples per performance; swept-time behavior is unmeasured.',
                'Each moving-camera path is checked at all 1,401 saved states; it is a declared path, not actor-following or camera-pose estimation.',
                'Geometric projections and simulator identities do not establish visible landmarks, learned detection, association, tracking or fusion.',
                'Both performances remain related to their accepted Step50 parent; no independent training/evaluation split or automatic training approval.',
            ],
        }
        require(report['images'] == 60 and report['joint_projection_checks'] == 1920
                and report['unique_timestamped_joint_targets'] == 384, 'Final capture budget differs')
        publish(out / 'report.json', report)
        archive = create_return(root, RETURN, collect_paths(root), prior_files=expected_files(True),
                                scope='Two qualified recorded motions, 60 native RGB images, four fixed cameras and one prescribed moving camera, with source ancestry and native geometry receipts. No new physics or learning.')
        print(STATUS, flush=True)
        print('STEP67_RETURN_PACKAGE_CREATED ' + str(archive), flush=True)
        print('STEP67_REVIEW ' + str(view / 'index.html'), flush=True)
        print('Next: inspect the new fixed and moving views, then return the ZIP and your observations.', flush=True)
        return 0
    except (Exception, KeyboardInterrupt) as error:
        if owned:
            try:
                publish(root / WORK / 'failure.json', {
                    'schema': 'dancemotion.step67.failure.v1', 'status': 'STEP67_FAILED',
                    'error_type': type(error).__name__, 'error': str(error),
                    'traceback': traceback.format_exc(), 'active_command': active_command,
                    'subprocess_returncode': getattr(error, 'returncode', None),
                    'commands_completed': commands, 'partial_outputs_preserved': True,
                    'automatic_retry': False, 'elapsed_seconds': time.monotonic() - started,
                })
                archive = create_return(root, FAILURE_RETURN, collect_paths(root), prior_files=expected_files(True),
                                        scope='Failed Step67 attempt with available partial native artifacts; no capture-success claim.')
                print('STEP67_FAILURE_RETURN_PACKAGE_CREATED ' + str(archive), flush=True)
            except Exception as secondary:
                print('STEP67_FAILURE_EVIDENCE_DIRECTORY ' + str(root / WORK), flush=True)
                print('STEP67_FAILURE_PACKET_ERROR ' + str(secondary), file=sys.stderr, flush=True)
        else:
            print('STEP67_PREFLIGHT_STOP no_new_capture_outputs_created', flush=True)
        print('STEP67_STOP ' + type(error).__name__ + ': ' + str(error), file=sys.stderr, flush=True)
        return 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True)
    raise SystemExit(run(parser.parse_args().project))
