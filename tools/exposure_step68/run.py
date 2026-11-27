#!/usr/bin/env python3
"""Measure existing Step67 images through the original native geometry path."""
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
from dm68_common import *
from dm68_verify import verify_measurements
from dm68_catalog import audit_catalog
from dm68_review import review_html

def execute(root, command, log_path):
    """Own one new child until exit, then publish its command/exit receipt."""
    command = [str(value) for value in command]
    print('STEP68_EXECUTE ' + ' '.join(command), flush=True)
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
                        print('STEP68_NATIVE_RUNNING elapsed=' + str(round(time.monotonic() - started)) + 's', flush=True)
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


def collect_paths(root):
    paths = set()
    for folder in (WORK, VIEW):
        directory = safe(root, folder, exists=False)
        if directory.is_dir():
            paths.update(path.relative_to(root).as_posix() for path in directory.rglob('*') if path.is_file())
    paths.update(PACKAGE + '/' + path.relative_to(HERE).as_posix()
                 for path in HERE.rglob('*') if path.is_file() and '__pycache__' not in path.parts)
    return paths


def run(project):
    raw = Path(project).expanduser()
    require(not raw.is_symlink(), 'Symlink project root refused')
    root = raw.resolve()
    require(root.is_dir() and HERE == root / PACKAGE, 'Run the installed Step68 package inside its project')
    owned, active_command = False, None
    commands = []
    started = time.monotonic()
    try:
        package_files = package_check(HERE)
        cp = checkpoint()
        guard_outputs(root)
        recheck(root, cp['files'])
        recheck(root, cp['native_files'])
        blender = shutil.which('blender')
        require(blender is not None, 'Use the existing Blender 5.0.1 on PATH')
        version = subprocess.run([blender, '--version'], capture_output=True, text=True, check=True, timeout=30)
        require(version.stdout.splitlines()[0].strip() == 'Blender 5.0.1', 'The accepted Blender 5.0.1 is required')
        modules = bind_modules(root)
        plan = build_plan(root, modules)
        preflight = read(HERE, 'evidence/source_preflight.json')
        require(preflight['status'] == 'STEP68_SOURCE_PREFLIGHT_VERIFIED'
                and preflight['plan_sha256'] == digest(encoded(plan)), 'Actual source plan differs from release preflight')
        # Verify each actual capture with its real saved native file before
        # claiming any new output directory. No placeholder .blend is accepted.
        for case in plan['cases']:
            verify_capture_state(root, case, modules)
        out = root / WORK
        out.mkdir(parents=True, exist_ok=False)
        owned = True
        publish(out / 'plan.json', plan)
        publish(out / 'step67_review.json', read(HERE, 'evidence/step67_review.json'))
        plan_hash = sha(out / 'plan.json')
        print('STEP68_PLAN_CREATED images_reused=60 new_images=0 native_mesh_samples=12 material_queries=24840', flush=True)
        results = []
        for case in plan['cases']:
            name = case['name']
            directory = root / case['work']
            directory.mkdir(exist_ok=False)
            command = [blender, '--factory-startup', '--disable-autoexec', '-b', '-t', '2',
                       '--python-exit-code', '1', '--python', PACKAGE + '/dm68_native.py', '--',
                       '--project', str(root), '--case', name]
            active_command = command
            commands.append(execute(root, command, directory / 'native_measurement.log'))
            active_command = None
            source, captures, capture_reports, _, _ = verify_capture_state(root, case, modules)
            summary, surface_plan, measurements, counts, domains = verify_measurements(root, case, source, captures, modules)
            catalog, store, supervisor, proof = audit_catalog(root, case, source, captures, summary, surface_plan, modules)
            for filename, value in (('observations.json', catalog.observations),
                                    ('supervision.json', catalog.supervision),
                                    ('artifacts.json', {'schema': 'dancemotion.artifact_registry.v1', 'items': catalog.assets}),
                                    ('catalog_proof.json', proof), ('camera_domains.json', domains)):
                publish(directory / filename, value)
            results.append({'case': case, 'proof': proof, 'counts': counts,
                            'capture_reports': capture_reports,
                            'native_measurement_sha256': sha(directory / 'measurements.json')})
            print('STEP68_CASE_VERIFIED ' + name + ' images_reused=30 surface_queries=12420 subsets=192', flush=True)
        require(sha(out / 'plan.json') == plan_hash, 'Frozen measurement plan changed')
        recheck(root, cp['files'])
        recheck(root, cp['native_files'])
        require(package_check(HERE) == package_files, 'Step68 package changed')
        loaded = check_imported_sources(root)
        view = root / VIEW
        view.mkdir(parents=True, exist_ok=False)
        publish(view / 'index.html', review_html(results))
        counts = {key: sum(result['counts'][key] for result in results)
                  for key in ('images_reused', 'world_timestamps', 'timestamped_joint_targets',
                              'joint_queries', 'surface_queries', 'native_mesh_snapshots')}
        counts['camera_subset_checks'] = sum(result['proof']['subset_count'] for result in results)
        require(counts == {'images_reused': 60, 'world_timestamps': 12, 'timestamped_joint_targets': 384,
                           'joint_queries': 1920, 'surface_queries': 24840, 'native_mesh_snapshots': 12,
                           'camera_subset_checks': 384}, 'Final measurement budget differs')
        output_hashes = {relative: sha(safe(root, relative)) for relative in sorted(collect_paths(root))}
        report = {
            'schema': 'dancemotion.step68.surface_exposure_verification.v1', 'status': STATUS,
            'counts': counts,
            'cases': [{'name': result['case']['name'], 'counts': result['counts'],
                       'catalog_status': result['proof']['status'],
                       'lineage_tokens': result['proof']['lineage_tokens'],
                       'native_measurement_sha256': result['native_measurement_sha256'],
                       'capture': result['capture_reports']} for result in results],
            'source_episodes': 2, 'related_source_groups': 1, 'split_assignment': 'unassigned',
            'new_images': 0, 'simulation_steps': 0, 'animation_rebuilt': False, 'native_scene_saved': False,
            'learned_inference': False, 'training_approved': False,
            'step67_user_visual_review': 'pending_user_observations',
            'exposure_review': 'pending_user_observations',
            'runtime_sources_replaced': [], 'all_bound_inputs_unchanged': True,
            'native_files_sha256': cp['native_files'], 'checkpoint_sha256': cp['files'],
            'scientific_source_sha256': loaded, 'package_sha256': package_files,
            'output_sha256': output_hashes, 'commands': commands,
            'elapsed_seconds': time.monotonic() - started,
            'limitations': [
                'Primitive material addresses are scene-local and are not uniform skin/body area samples.',
                'Far-side or overlapping component material points can be obstructed even when their body part is visible.',
                'Joint-center first-surface queries and material exposure do not establish anatomical-joint visibility.',
                'Six original timestamps per scene are sparse measurements, not continuous visibility trajectories.',
                'Ordinary-Python ray recheck reuses the native pass intersection algorithm; it is not a second ray algorithm.',
                'This step reuses the native capture files and establishes no learned detection, identity association, tracking or fusion.',
                'Two closely related performances retain their source ancestry; no independent train/test split is assigned.',
            ],
        }
        publish(out / 'report.json', report)
        archive = create_return(root, RETURN, collect_paths(root),
            prior_files={**cp['files'], **cp['native_files']},
            scope='Twelve copied native mesh samples, 24,840 primitive material-point queries, 1,920 joint first-surface queries and 384 current-camera subset checks for the two existing Step67 scenes. Sixty original PNGs are referenced by their hashes, not regenerated or duplicated. No new physics or learned inference.')
        print(STATUS, flush=True)
        print('STEP68_RETURN_PACKAGE_CREATED ' + str(archive), flush=True)
        print('STEP68_REVIEW ' + str(view / 'index.html'), flush=True)
        print('Next: inspect the original images and measured exposure support, then return the ZIP and observations.', flush=True)
        return 0
    except (Exception, KeyboardInterrupt) as error:
        if owned:
            try:
                publish(root / WORK / 'failure.json', {
                    'schema': 'dancemotion.step68.failure.v1', 'status': 'STEP68_FAILED',
                    'error_type': type(error).__name__, 'error': str(error), 'traceback': traceback.format_exc(),
                    'active_command': active_command, 'subprocess_returncode': getattr(error, 'returncode', None),
                    'commands_completed': commands, 'partial_outputs_preserved': True, 'automatic_retry': False,
                })
                cp = checkpoint()
                archive = create_return(root, FAILURE_RETURN, collect_paths(root),
                    prior_files={**cp['files'], **cp['native_files']},
                    scope='Failed Step68 attempt with available partial artifacts; no successful measurement or Catalog claim.')
                print('STEP68_FAILURE_RETURN_PACKAGE_CREATED ' + str(archive), flush=True)
            except Exception as secondary:
                print('STEP68_FAILURE_EVIDENCE_DIRECTORY ' + str(root / WORK), flush=True)
                print('STEP68_FAILURE_PACKET_ERROR ' + str(secondary), file=sys.stderr, flush=True)
        else:
            print('STEP68_PREFLIGHT_STOP no_new_measurement_outputs_created', flush=True)
        print('STEP68_STOP ' + type(error).__name__ + ': ' + str(error), file=sys.stderr, flush=True)
        return 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True)
    raise SystemExit(run(parser.parse_args().project))

