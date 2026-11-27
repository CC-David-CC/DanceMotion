#!/usr/bin/env python3
"""Run the next bounded crowd experiment in the existing DanceMotion project."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

sys.dont_write_bytecode = True
from dm65_common import *


LIMITATIONS = [
    'Ten optical instances reuse two source recordings from one parent experiment; this adds scene complexity, not independent motion diversity.',
    'The accepted Step52 ten-person layout is reused exactly. Step64 retains its separate special three-person attribution arrangement.',
    'Five original timestamps span 0.96 seconds; this is sampled temporal evidence, not continuous video or swept-time certification.',
    'Original fixed-camera framing gates remain in force. The explicitly declared v2 moving camera permits measured partial/outside actor framing.',
    'Material-point exposure includes overlapping component surfaces and cannot be interpreted as visible external body area.',
    'A first-hit owner at an anatomical-joint ray does not establish that joint visibility or detectability.',
    'Complete world identities, hidden poses, ideal camera calibration and obstruction labels remain supervisor-side.',
    'Observation withholding is a declared delivery experiment, not measured network loss. Retained history does not establish current exposure.',
    'All surface rays are recomputed in a separate Python process using the same accepted intersector; this is not an independent intersection algorithm.',
    'No new physical integration, multi-person interaction dynamics, learned detection, association, tracking, fusion or training result is established.',
]


def return_paths(root, package_files):
    paths = collect_return_paths(root)
    paths.update(PACKAGE + '/' + name for name in package_files)
    paths.add(PACKAGE + '/SHA256SUMS.json')
    return paths


def run(root):
    root = Path(root).resolve()
    require(root.is_dir() and HERE == root / PACKAGE,
            'Extract this package into PROJECT/tools/crowd_step65, then run it from that project')
    owned = False
    commands = []
    started = time.monotonic()
    package_files, cp = {}, checkpoint()
    try:
        guard_outputs(root)
        package_files = package_check(HERE)
        recheck(root, cp['files'])
        validate_native_file(root)
        blender = shutil.which('blender')
        require(blender is not None, 'Blender is not on PATH; use the existing installation')
        version = subprocess.run([blender, '--version'], check=True, capture_output=True, text=True, timeout=30)
        require(version.stdout.splitlines()[0].strip() == 'Blender 5.0.1', 'Use the accepted Blender 5.0.1')
        print('STEP65_ACCEPTED_CHECKPOINT step64_review=complete ten_person_scene=reused', flush=True)
        modules = bind_modules(root)
        plan, source = build_plan(root, modules)
        check_imported_sources(root)
        (root / WORK).mkdir(parents=True, exist_ok=False)
        owned = True
        publish(root / WORK / 'plan.json', plan)
        plan_hash = sha(root / WORK / 'plan.json')
        publish(root / FIXED_SCHEDULE, schedule_request(root, modules, list(FIXED)))
        publish(root / MOVING_SCHEDULE, schedule_request(root, modules, [CAMERA]))
        print('STEP65_PLAN_CREATED people=10 frames=701,725,749,773,797 fixed_RGB=20 moving_RGB=5 simulation_steps=0', flush=True)
        native_command = [blender, '--factory-startup', '--disable-autoexec', '-b', '-t', '2',
                          '--python-exit-code', '1', '--python', 'tools/capture_step40/capture.py', '--',
                          '--project', str(root), '--inspection-report', INSPECTION]
        commands.append(execute(root, native_command + ['--schedule', FIXED_SCHEDULE,
                        '--output-name', FIXED_CAPTURE], root / WORK / 'fixed_capture.log'))
        commands.append(execute(root, [sys.executable, '-B', 'tools/capture_step40/verify.py',
                        '--project', str(root), '--output-name', FIXED_CAPTURE],
                        root / WORK / 'fixed_verify.log'))
        fixed_report = read(root, 'data/' + FIXED_CAPTURE + '/report.json')
        require(fixed_report['annotations_sha256'] == sha(safe(root, FIXED_ANNOTATION)),
                'Fixed baseline changed after its separate verification')
        publish(root / REQUEST, camera_request(root))
        commands.append(execute(root, native_command + ['--schedule', MOVING_SCHEDULE,
                        '--camera-request', REQUEST, '--output-name', MOVING_CAPTURE],
                        root / WORK / 'moving_capture.log'))
        commands.append(execute(root, [sys.executable, '-B', 'tools/capture_step40/verify.py',
                        '--project', str(root), '--output-name', MOVING_CAPTURE],
                        root / WORK / 'moving_verify.log'))
        from dm65_verify import verify_capture, verify_measurements
        captures, capture_reports = verify_capture(root, modules)
        commands.append(execute(root, [blender, '--factory-startup', '--disable-autoexec', '-b', '-t', '2',
                        '--python-exit-code', '1', '--python', PACKAGE + '/dm65_native.py', '--',
                        '--project', str(root)], root / WORK / 'native_measurement.log'))
        summary, surface_plan, measurements, counts, domains = verify_measurements(root, source, captures, modules)
        from dm65_catalog import build_catalog, audit_catalog
        from dm65_review import review_html
        catalog, store, supervisor = build_catalog(root, source, captures, modules, summary, CATALOG_PATHS)
        proof = audit_catalog(catalog, store, supervisor, design(), modules)
        for name, obj in (('observations', catalog.observations), ('supervision', catalog.supervision),
                          ('artifacts', {'schema': 'dancemotion.artifact_registry.v1', 'items': catalog.assets}),
                          ('catalog_proof', proof)):
            publish(root / WORK / (name + '.json'), obj)
        (root / VIEW).mkdir(parents=True, exist_ok=False)
        page = review_html(captures, measurements, surface_plan, design(), proof, domains)
        publish(root / VIEW / 'index.html', page.encode('utf-8') if isinstance(page, str) else page)
        require(sha(root / WORK / 'plan.json') == plan_hash, 'Frozen experiment plan changed')
        validate_native_file(root)
        recheck(root, cp['files'])
        package_check(HERE)
        check_imported_sources(root)
        outputs = {rel: sha(safe(root, rel)) for rel in sorted(collect_return_paths(root))}
        report = {'schema': 'dancemotion.step65.verification.v1', 'status': STATUS,
                  'counts': counts, 'catalog_status': proof['status'], 'capture': capture_reports,
                  'geometry_tolerance_m': 1e-6, 'projection_tolerance_px': .002,
                  'surface_endpoint_tolerance_m': 1e-7,
                  'checkpoint_files_unchanged': True, 'runtime_sources_replaced': [],
                  'source_performances': 2, 'parent_experiments': 1, 'split_assignment': 'unassigned',
                  'new_simulation_steps': 0, 'animation_rebuilt': False, 'native_scene_saved': False,
                  'coupled_multi_person_physics': False, 'learned_inference': False,
                  'accepted_native_scene': cp['native_file'],
                  'step64_visual_approval': cp['step64_visual_approval'],
                  'visual_review': 'pending_for_new_step65_images',
                  'commands': commands, 'elapsed_seconds': time.monotonic() - started,
                  'checkpoint_sha256': cp['files'], 'package_sha256': package_files,
                  'output_sha256': outputs, 'limitations': LIMITATIONS}
        publish(root / WORK / 'report.json', report)
        archive = create_return(root, RETURN, return_paths(root, package_files), prior_files=cp['files'],
                scope='Twenty-five new RGB images of the accepted ten-person scene, five copied native meshes, material-point attribution, frustum geometry and causal observation delivery. No new physics or learned inference.')
        print(STATUS, flush=True)
        print('STEP65_RETURN_PACKAGE_CREATED ' + str(archive), flush=True)
        print('STEP65_REVIEW ' + str(root / VIEW / 'index.html'), flush=True)
        print('Next: inspect the ten-person fixed and moving views, then return the ZIP and observations.', flush=True)
        return 0
    except (Exception, KeyboardInterrupt) as error:
        if owned:
            failure = {'schema': 'dancemotion.step65.failure.v1', 'status': 'STEP65_FAILED',
                       'error_type': type(error).__name__, 'error': str(error),
                       'traceback': traceback.format_exc(), 'commands_completed': commands,
                       'elapsed_seconds': time.monotonic() - started, 'partial_outputs_preserved': True,
                       'automatic_retry': False, 'checkpoint_sha256': cp['files']}
            try:
                publish(root / WORK / 'failure.json', failure)
                archive = create_return(root, FAILURE_RETURN, return_paths(root, package_files),
                        prior_files=cp['files'], scope='Failed Step65 attempt; preserve every available output and disagreement. No success claim.')
                print('STEP65_FAILED_RETURN_PACKAGE_CREATED ' + str(archive), flush=True)
            except Exception as packing_error:
                print('STEP65_FAILURE_EVIDENCE_DIRECTORY ' + str(root / WORK), flush=True)
                print('Failure ZIP could not be created: ' + str(packing_error), flush=True)
        else:
            print('STEP65_PREFLIGHT_FAILED no_experiment_outputs_created', flush=True)
        print('STEP65_FAILED ' + type(error).__name__ + ': ' + str(error), file=sys.stderr, flush=True)
        return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', default='.', help='Existing DanceMotion project directory')
    args = parser.parse_args()
    return run(Path(args.project).expanduser().resolve())


if __name__ == '__main__':
    raise SystemExit(main())
