"""Run the unchanged Step40 verifier in a fresh Blender Python process.

Capture calibration and its exact recomputation share one native Python runtime.
The outer learning Python consumes hash-bound results and never recomputes that
camera contract. This wrapper does not render, open/save a scene, or simulate.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path
import platform
import sys
from types import SimpleNamespace

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))
from dm72_io import ordinary, publish, read, require, sha


def run(args):
    root = Path(args.bundle).resolve()
    project = root / 'project'
    receipt_path = root / args.receipt
    require(args.case in ('synchronous', 'cross_phase', 'left', 'right')
            and args.partition in ('fixed', 'moving'), 'Unknown native verification case')
    require(args.receipt.startswith('results/capture/') and '..' not in Path(args.receipt).parts
            and not Path(args.receipt).is_absolute() and not receipt_path.exists(),
            'Native receipt must be a new capture result')
    require(args.output_name.startswith('capture_step72_') and '/' not in args.output_name,
            'Unexpected native capture output name')
    import bpy
    binary = Path(bpy.app.binary_path).resolve()
    require(bpy.app.version_string == '5.0.1' and str(binary) == args.expected_blender_path
            and sha(binary) == args.expected_blender_sha256, 'Verifier must use the bound capture Blender binary')
    ann_relative = 'data/' + args.output_name + '/annotations.json'
    report_relative = 'data/' + args.output_name + '/report.json'
    annotation_path = ordinary(project, ann_relative)
    annotation_sha = sha(annotation_path)
    annotation = read(project, ann_relative)
    cameras = ['room_NE', 'room_NW', 'room_SW', 'room_SE'] if args.partition == 'fixed' else ['camera_sweep_001']
    require(annotation['output_name'] == args.output_name and annotation['camera_order'] == cameras
            and annotation['source_manifest'] == 'data/physics_step72_' + args.case + '.json'
            and annotation['inspection_report'] == 'data/physics_step72_' + args.case + '_inspection_report.json',
            'Native verification arguments do not identify the actual capture')
    require(annotation['native_checks']['blender_version'] == bpy.app.version_string,
            'Capture and verification engine versions differ')
    original = ordinary(project, 'tools/capture_step40/verify.py')
    original_sha = sha(original)
    sys.path.insert(0, str(original.parent))
    sys.path.insert(0, str(project / 'src'))
    spec = importlib.util.spec_from_file_location('_dm72_original_capture_verify', original)
    verifier = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = verifier
    spec.loader.exec_module(verifier)
    require(Path(verifier.__file__).resolve() == original.resolve(), 'Wrong original verifier module')
    print('STEP72_NATIVE_VERIFY original=' + str(original) + ' python=' + platform.python_version(), flush=True)
    # This is the unmodified verifier's complete implementation and publication.
    verifier.run(SimpleNamespace(project=str(project), output_name=args.output_name, bundle=False))
    require(sha(original) == original_sha and sha(annotation_path) == annotation_sha,
            'Verifier source or annotations changed during native verification')
    report = read(project, report_relative)
    expected_status = 'FIXED_CAMERA_SMOKE_VERIFIED' if args.partition == 'fixed' else 'SAMPLED_CAMERA_SMOKE_VERIFIED'
    require(report['status'] == expected_status and report['annotations_sha256'] == annotation_sha,
            'Original native verifier did not publish its successful result')
    project_inputs = dict(annotation['input_sha256'])
    for path, expected in project_inputs.items():
        require(sha(ordinary(project, path)) == expected, 'Native input changed: ' + path)
    images = []
    for image in annotation['images']:
        require(sha(ordinary(project, image['path'])) == image['file']['sha256'], 'Verified PNG changed')
        images.append({'path': 'project/' + image['path'], 'sha256': image['file']['sha256'],
                       'source_frame': image['source_frame'], 'camera_id': image['camera_id']})
    preview = annotation['preview']
    require(sha(ordinary(project, preview['path'])) == preview['sha256'], 'Verified preview changed')
    project_code = {}
    for module in tuple(sys.modules.values()):
        location = getattr(module, '__file__', None)
        if not location:
            continue
        path = Path(location).resolve()
        if path.is_file() and path.suffix == '.py' and path.is_relative_to(project):
            relative = path.relative_to(project).as_posix()
            project_code[relative] = sha(ordinary(project, relative))
    # The original producer records its capture-folder implementation bytes.
    for name, expected in annotation['implementation_sha256'].items():
        relative = 'tools/capture_step40/' + name
        require('/' not in name and sha(ordinary(project, relative)) == expected,
                'Original capture implementation changed: ' + name)
        project_code[relative] = expected
    project_code['tools/capture_step40/verify.py'] = original_sha
    python_executable = Path(sys.executable).resolve()
    runtime = {
        'blender_version': bpy.app.version_string,
        'blender_build_hash': bpy.app.build_hash.decode('ascii', errors='replace'),
        'blender_binary_path': str(binary), 'blender_binary_sha256': sha(binary),
        'python_version': platform.python_version(), 'python_implementation': platform.python_implementation(),
        'python_executable_path': str(python_executable),
        'python_executable_sha256': sha(python_executable),
        'pid': os.getpid(), 'process_role': 'separate_native_verification',
    }
    receipt = {
        'schema': 'dancemotion.step72.native_verification.v1',
        'status': 'STEP72_NATIVE_CAPTURE_VERIFICATION_COMPLETE',
        'case': args.case, 'partition': args.partition, 'output_name': args.output_name,
        'runtime': runtime, 'expected_capture_blender_path': args.expected_blender_path,
        'expected_capture_blender_sha256': args.expected_blender_sha256,
        'original_verifier_returned': True,
        'annotations_path': 'project/' + ann_relative, 'annotations_sha256': annotation_sha,
        'report_path': 'project/' + report_relative, 'report_sha256': sha(ordinary(project, report_relative)),
        'preview_path': 'project/' + preview['path'], 'preview_sha256': preview['sha256'],
        'project_input_sha256': project_inputs, 'project_code_sha256': dict(sorted(project_code.items())),
        'release_code_sha256': {name: sha(ordinary(CODE, name)) for name in ('dm72_native_verify.py', 'dm72_io.py')},
        'image_files': images, 'source_frames': annotation['selected_source_frames'], 'camera_order': cameras,
        'verification': report,
        'rendered_images': 0, 'simulation_steps': 0, 'native_scene_saved': False,
        'scope': 'Full unchanged original verification in the native Python; stored render witnesses checked, no rerender',
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    publish(receipt_path, receipt)
    print(receipt['status'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', required=True)
    parser.add_argument('--case', required=True)
    parser.add_argument('--partition', required=True)
    parser.add_argument('--output-name', required=True)
    parser.add_argument('--receipt', required=True)
    parser.add_argument('--expected-blender-path', required=True)
    parser.add_argument('--expected-blender-sha256', required=True)
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    run(parser.parse_args(argv))
