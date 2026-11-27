#!/usr/bin/env python3
"""Run the bounded three-dancer attribution experiment in the existing project."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

sys.dont_write_bytecode = True
from dm64_common import *
from dm64_verify import verify_native_source, verify_capture, verify_measurements
from dm64_catalog import build_catalog, audit_catalog
from dm64_review import validate_witnesses, review_html

LIMITATIONS = [
    'Three optical instances from two already accepted recordings and one parent experiment; no new independent performance.',
    'Only constant XY placement changes; all recorded rotations, Z positions and original timestamps remain source-bound.',
    'Independent recording composition does not establish coupled three-person dynamics or contact.',
    'Three sparse timestamps and four fixed cameras; no continuous-time obstruction or moving-camera generalization claim.',
    'First-hit owner at a joint ray does not establish anatomical joint visibility.',
    'Persistent triangle-centroid exposure is sparse geometric support, not dense segmentation or visible body-area percentage.',
    'World identities, grouping, complete hidden pose and ideal camera parameters remain supervisor-side.',
    'No learned detection, identity association, tracking, reconstruction, camera estimation, fusion or training result.',
    'Separate-process ray recomputation uses the same inherited intersector; it is not an independent ray algorithm.',
    'New native execution, visual inspection and independent return review remain distinct evidence steps.',
]


def return_paths(root, package_files):
    paths = collect_return_paths(root)
    paths.update('tools/attribution_step64/' + name for name in package_files)
    paths.add('tools/attribution_step64/SHA256SUMS.json')
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', default='.', help='Existing DanceMotion project directory')
    args = parser.parse_args()
    root = Path(args.project).expanduser().resolve()
    require(root.is_dir() and HERE == root / 'tools/attribution_step64',
            'Extract the ZIP into PROJECT/tools/attribution_step64, then run from that project')
    package_files = package_check(HERE)
    cp, d = checkpoint(), design()
    guard_outputs(root)
    (root / WORK).mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    commands = []
    try:
        print('STEP64_CHECK_ACCEPTED_INPUTS step63_visual_approval=complete', flush=True)
        recheck(root, cp['files'])
        blender = shutil.which('blender')
        require(blender is not None, 'Blender is not on PATH; this package installs nothing')
        version = subprocess.run([blender, '--version'], check=True, capture_output=True, text=True, timeout=30)
        require(version.stdout.splitlines()[0].strip() == 'Blender 5.0.1', 'Use the accepted Blender 5.0.1')
        modules = bind_modules(root)
        plan, compiled = build_plan(root, modules)
        check_imported_sources(root)
        publish(root / WORK / 'plan.json', plan)
        plan_hash = sha(root / WORK / 'plan.json')
        publish(root / REQUEST, d['instances'])
        print('STEP64_PLAN_CREATED people=3 images=12 frames=701,749,797 new_simulation_steps=0', flush=True)
        commands.append(execute(root, [sys.executable, '-B', 'src/recorded_motion.py',
                '--instances', REQUEST, '--output-name', 'physics_step64'], root / WORK / 'import.log'))
        commands.append(execute(root, [blender, '--factory-startup', '--disable-autoexec', '-b', '-t', '2',
                '--python-exit-code', '1', '--python', 'src/inspection_scene.py', '--', SOURCE,
                '--output-name', 'physics_step64_inspection', '--viewport-shading', 'rendered'],
                root / WORK / 'inspection.log'))
        native = verify_native_source(root, compiled, modules)
        schedule = {'schema': modules['capture_schedule'].WORK_REQUEST_SCHEMA,
                    'source_manifest': SOURCE, 'source_sha256': sha(safe(root, SOURCE)),
                    'source_fps': 100, 'source_frames': d['source_frames'],
                    'presentation_fps': None, 'camera_order': d['fixed_camera_order']}
        publish(root / SCHEDULE, modules['capture_schedule'].validate_request(schedule))
        commands.append(execute(root, [blender, '--factory-startup', '--disable-autoexec', '-b', '-t', '2',
                '--python-exit-code', '1', '--python', 'tools/capture_step40/capture.py', '--',
                '--project', str(root), '--inspection-report', INSPECTION,
                '--schedule', SCHEDULE, '--output-name', CAPTURE], root / WORK / 'capture.log'))
        commands.append(execute(root, [sys.executable, '-B', 'tools/capture_step40/verify.py',
                '--project', str(root), '--output-name', CAPTURE], root / WORK / 'capture_verify.log'))
        ann, capture_report = verify_capture(root, modules)
        commands.append(execute(root, [blender, '--factory-startup', '--disable-autoexec', '-b', '-t', '2',
                '--python-exit-code', '1', '--python', 'tools/attribution_step64/dm64_native.py', '--',
                '--project', str(root)], root / WORK / 'native_measurement.log'))
        # This process is ordinary Python and did not execute the native measurement pass.
        # Every returned ray is recomputed from the freshly copied mesh with the existing engine.
        source = read(root, SOURCE)
        summary, surface_plan, measurements, counts = verify_measurements(root, source, ann, modules)
        witness_report = validate_witnesses(d, surface_plan, measurements)
        publish(root / WORK / 'witnesses.json', witness_report)
        catalog, store, supervisor = build_catalog(root, source, ann, modules, summary, CATALOG_PATHS)
        proof = audit_catalog(catalog, store, supervisor, d)
        for name, obj in (('observations', catalog.observations), ('supervision', catalog.supervision),
                          ('artifacts', {'schema': 'dancemotion.artifact_registry.v1', 'items': catalog.assets}),
                          ('catalog_proof', proof)):
            publish(root / WORK / (name + '.json'), obj)
        (root / VIEW).mkdir(parents=True, exist_ok=False)
        page = review_html(ann, measurements, surface_plan, d, witness_report, proof)
        publish(root / VIEW / 'index.html', page.encode('utf-8') if isinstance(page, str) else page)
        require(sha(root / WORK / 'plan.json') == plan_hash, 'Experiment plan changed during execution')
        # Bind source .blend bytes even though the return deliberately includes receipts, not the native file.
        require(sha(safe(root, BLEND)) == native['blend_sha256'], 'New native scene changed during measurement')
        recheck(root, cp['files'])
        package_check(HERE)
        check_imported_sources(root)
        outputs = {rel: sha(safe(root, rel)) for rel in sorted(collect_return_paths(root))}
        report = {'schema': 'dancemotion.step64.attribution_verification.v1', 'status': STATUS,
                  'counts': counts, 'locked_witness_status': witness_report['status'],
                  'catalog_status': proof['status'], 'capture': capture_report,
                  'geometry_tolerance_m': 1e-6, 'projection_tolerance_px': .002,
                  'surface_endpoint_tolerance_m': 1e-7,
                  'checkpoint_files_unchanged': True, 'runtime_sources_replaced': [],
                  'source_performances': 2, 'parent_experiments': 1, 'split_assignment': 'unassigned',
                  'new_simulation_steps': 0, 'coupled_multi_person_physics': False,
                  'learned_inference': False, 'native_scene': BLEND, 'native_scene_sha256': native['blend_sha256'],
                  'step63': 'closed; returned evidence verified and user visual approval complete',
                  'visual_review': 'pending_for_new_step64_images',
                  'commands': commands, 'elapsed_seconds': time.monotonic() - started,
                  'checkpoint_sha256': cp['files'], 'package_sha256': package_files,
                  'output_sha256': outputs, 'limitations': LIMITATIONS}
        publish(root / WORK / 'report.json', report)
        archive = create_return(root, RETURN, return_paths(root, package_files), prior_files=cp['files'],
                scope='Fresh three-person native scene, 12 RGB images, copied meshes and sampled geometric attribution. No new physics or learned inference.')
        print(STATUS, flush=True)
        print('STEP64_RETURN_PACKAGE_CREATED ' + str(archive), flush=True)
        print('STEP64_REVIEW ' + str(root / VIEW / 'index.html'), flush=True)
        print('Next: inspect the three-person views and camera selections, then return the ZIP and observations.', flush=True)
        return 0
    except (Exception, KeyboardInterrupt) as error:
        failure = {'schema': 'dancemotion.step64.failure.v1', 'status': 'STEP64_FAILED',
                   'error_type': type(error).__name__, 'error': str(error), 'traceback': traceback.format_exc(),
                   'commands_completed': commands, 'elapsed_seconds': time.monotonic() - started,
                   'partial_outputs_preserved': True, 'automatic_retry': False,
                   'checkpoint_sha256': cp['files']}
        try:
            publish(root / WORK / 'failure.json', failure)
            archive = create_return(root, FAILURE_RETURN, return_paths(root, package_files),
                    prior_files=cp['files'], scope='Failed Step64 attempt; preserve native disagreement and all available evidence. No success claim.')
            print('STEP64_FAILED_RETURN_PACKAGE_CREATED ' + str(archive), flush=True)
        except Exception as packing_error:
            print('STEP64_FAILURE_EVIDENCE_DIRECTORY ' + str(root / WORK), flush=True)
            print('Failure ZIP could not be created: ' + str(packing_error), flush=True)
        print('STEP64_FAILED ' + type(error).__name__ + ': ' + str(error), file=sys.stderr, flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
