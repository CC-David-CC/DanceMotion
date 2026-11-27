"""Run the frozen comparison, or hand verified native capture to a learning host.

CLI: --stage capture --device cuda:0 --blender /usr/bin/blender on the capture
host; --stage learn --device cuda:0 on a verified copy of that completed capture.
The default all stage preserves the original run(device, blender_argument) API.
Capture uses only the standard-library outer Python and native Blender. Learning
uses the pinned numerical environment. Native executable paths in capture proof
are historical metadata and are never resolved on the learning host.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import platform
import sys
import time
import traceback

sys.dont_write_bytecode = True
from archive_run import create_archive
from dm72_io import files_under, ordinary, package_check, publish, read, require, sha
from dm72_runtime import resolve_blender, execute

READY = 'results/capture_ready.json'
CAPTURE_REPORT = 'results/capture/report.json'
PROBE_REPORT = 'results/runtime/render_probe/report.json'
READY_SCHEMA = 'dancemotion.step72.capture_ready.v1'


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def host_identity(root):
    """Execution identity without importing a numerical or graphics dependency."""
    return {'hostname': platform.node(), 'platform': platform.platform(),
            'python': sys.version, 'executable': sys.executable,
            'process_id': os.getpid(), 'run_root': str(root)}


def environment(device):
    import numpy as np
    import PIL
    import torch
    require(torch.__version__.split('+')[0] == '2.14.1', 'Use PyTorch2.14.1 for the unchanged source checkpoint experiment')
    require(np.__version__ == '2.5.4' and PIL.__version__ == '13.0.0',
            'Use NumPy2.5.4 and Pillow13.0.0, matching the accepted preprocessing runtime')
    result = {'python': sys.version, 'executable': sys.executable, 'platform': platform.platform(),
              'hostname': platform.node(), 'torch': torch.__version__, 'numpy': np.__version__,
              'pillow': PIL.__version__, 'requested_device': device,
              'cuda_runtime': torch.version.cuda, 'cuda_available': torch.cuda.is_available()}
    if device == 'cuda:0':
        require(torch.cuda.is_available(), 'Requested CUDA is unavailable; no CPU fallback is performed')
        probe = torch.tensor([1., 2., 3.], device='cuda:0')
        require(float((probe * probe).sum().item()) == 14., 'CUDA arithmetic probe failed')
        torch.cuda.synchronize()
        props = torch.cuda.get_device_properties(0)
        result['cuda_device'] = {'name': props.name, 'total_memory_bytes': props.total_memory,
                                 'capability': list(torch.cuda.get_device_capability(0)),
                                 'arithmetic_probe_passed': True}
        del probe
        torch.cuda.empty_cache()
    return result


def archive_finished(root, failure):
    suffix = '_failure_full.zip' if failure else '_full.zip'
    archive = root.parent / (root.name + suffix)
    result = create_archive(root, archive)
    publish(Path(str(archive) + '.sha256'), (result['sha256'] + '  ' + archive.name + '\n').encode())
    print('STEP72_FULL_ARCHIVE_CREATED ' + str(archive), flush=True)
    print('STEP72_ARCHIVE_SHA256 ' + result['sha256'], flush=True)
    print('STEP72_ARCHIVE_BYTES ' + str(result['archive_bytes']), flush=True)
    print('STEP72_COPY_BACK_BEFORE_CLEARING ' + str(archive), flush=True)
    return result


def capture_snapshot(root):
    """Every source and completed capture file, before the ready commit marker."""
    return {name: sha(path) for name, path in files_under(root).items() if name != READY}


def check_capture_snapshot(root, ready, *, exact_inventory):
    expected = ready.get('payload_files_sha256')
    require(isinstance(expected, dict) and expected and READY not in expected,
            'Capture handoff payload bindings are missing')
    if exact_inventory:
        require(set(files_under(root)) == set(expected) | {READY},
                'Capture handoff inventory changed or learning outputs already exist')
    for name, digest in expected.items():
        require(isinstance(digest, str) and sha(ordinary(root, name)) == digest,
                'Frozen capture payload changed: ' + name)


def validate_capture_ready(root, device, original):
    """Recheck transferred proof with no native executable or image rerender."""
    ready = read(root, READY)
    require(ready.get('schema') == READY_SCHEMA and ready.get('status') == 'STEP72_CAPTURE_READY'
            and ready.get('capture_complete') is True and ready.get('learner_executed') is False,
            'Completed capture handoff required')
    require(ready.get('intended_learning_device') == device,
            'Learning device differs from the declared capture handoff')
    require(ready.get('immutable_input_manifest_sha256') == original['manifest_sha256']
            and ready.get('selection_sha256') == sha(ordinary(root, 'selection.json')),
            'Capture handoff is detached from this immutable release or selection')
    require(ready.get('images_rendered') == 480 and ready.get('native_verifications') == 8,
            'Capture handoff count differs from the frozen experiment')
    require(isinstance(ready.get('capture_host'), dict)
            and all(isinstance(ready['capture_host'].get(k), str) and ready['capture_host'][k]
                    for k in ('hostname', 'platform', 'python', 'executable', 'run_root')),
            'Capture host identity is incomplete')
    check_capture_snapshot(root, ready, exact_inventory=True)
    require(ready.get('capture_report_path') == CAPTURE_REPORT
            and ready.get('capture_report_sha256') == sha(ordinary(root, CAPTURE_REPORT))
            and ready.get('render_probe_report_path') == PROBE_REPORT
            and ready.get('render_probe_report_sha256') == sha(ordinary(root, PROBE_REPORT)),
            'Capture handoff report binding changed')
    probe = read(root, PROBE_REPORT)
    require(probe.get('schema') == 'dancemotion.step72.native_render_runtime.v1'
            and probe.get('succeeded') is True and probe.get('render_completed') is True
            and probe.get('blender_version') == '5.0.1'
            and probe.get('require_accelerated') is (device == 'cuda:0'),
            'Successful correctly scoped native graphics check required')
    if device == 'cuda:0':
        require(probe.get('hardware_graphics_established') is True,
                'Accelerated native capture was not established on the capture host')
    from dm72_capture import CASES, PARTITIONS, load_capture, _process_receipt
    probe_process = _process_receipt(root, 'results/runtime/render_probe.receipt.json')
    runtime = read(root, 'results/runtime/blender_runtime.json')
    require(runtime.get('succeeded') is True and runtime['selected']['exact_version'] is True,
            'Successful exact-version native runtime receipt required')
    native_binary = runtime['selected']['executable']
    native_sha = runtime['selected']['executable_sha256']
    require(probe_process['command'][0] == native_binary,
            'Graphics check used a different native executable')
    if device == 'cuda:0':
        require('--require-accelerated' in probe_process['command'],
                'Graphics check command did not require acceleration')
    proofs = []
    for case in CASES:
        for partition in PARTITIONS:
            _, _, proof = load_capture(root, case, partition)
            require(proof['native_runtime']['blender_binary_path'] == native_binary
                    and proof['native_runtime']['blender_binary_sha256'] == native_sha,
                    'Captures do not share the probed native Blender executable')
            proofs.append(proof)
    capture_report = read(root, CAPTURE_REPORT)
    require(capture_report.get('schema') == 'dancemotion.step72.capture.v1'
            and capture_report.get('status') == 'STEP72_FIVE_CAMERA_COVERAGE_CAPTURE_VERIFIED'
            and capture_report.get('images') == 480 and capture_report.get('captures') == proofs
            and capture_report.get('selection_sha256') == ready['selection_sha256']
            and capture_report.get('capture_and_verification_blender_sha256') == native_sha
            and capture_report.get('learner_executed') is False,
            'Full native capture aggregate does not reproduce after handoff')
    expected_commands = [probe_process] + capture_report['commands']
    require(ready.get('commands') == expected_commands,
            'Capture command provenance differs from the owned process receipts')
    return ready


def capture_stage(root, device, blender_argument, original, commands, state):
    """Produce and verify all native observations; publish a single commit marker."""
    output = root / 'results'
    capture_started = time.perf_counter()
    host = host_identity(root)
    publish(output / 'capture_environment.json', {
        'schema': 'dancemotion.step72.capture_environment.v1', 'host': host,
        'intended_learning_device': device,
        'device_scope': 'The device names the later learning stage. Native capture has its own graphics check.',
        'torch_imported_or_required_by_capture_stage': False})
    exp = read(root, 'experiment.json')
    require(exp['selection_file_sha256'] == sha(root / 'selection.json'), 'Selection binding changed')
    from dm72_selection import verify_selection
    state['active_stage'] = 'frozen_selection_recheck'
    publish(output / 'selection_recheck.json', verify_selection(root / 'project', read(root, 'selection.json')))
    print('STEP72_SELECTION_REPRODUCED training_records=320 reserved_records=160', flush=True)
    runtime_evidence = output / 'runtime'
    runtime_evidence.mkdir(exist_ok=False)
    state['active_stage'] = 'native_runtime'
    blender = resolve_blender(blender_argument, root.parent / 'runtime', runtime_evidence)
    probe = [str(blender), '--factory-startup', '--disable-autoexec', '-b', '-t', '2',
             '--python-exit-code', '1', '--python', str(root / 'dm72_render_probe.py'), '--',
             '--output', str(runtime_evidence / 'render_probe')]
    if device == 'cuda:0':
        probe.append('--require-accelerated')
    commands.append(execute(root, probe, runtime_evidence / 'render_probe.log'))
    state['active_stage'] = 'native_capture'
    from dm72_capture import capture
    capture_report = capture(root, blender, execute)
    require(capture_report['images'] == 480, 'Frozen render count changed')
    commands.extend(capture_report['commands'])
    print(capture_report['status'], flush=True)
    require(package_check(root) == original, 'Inputs changed during native capture')
    state['active_stage'] = 'capture_handoff'
    ready = {
        'schema': READY_SCHEMA, 'status': 'STEP72_CAPTURE_READY',
        'capture_complete': True, 'learner_executed': False,
        'completed_utc': utc_now(), 'capture_host': host,
        'intended_learning_device': device,
        'images_rendered': 480, 'native_verifications': 8,
        'immutable_input_manifest_sha256': original['manifest_sha256'],
        'selection_sha256': sha(ordinary(root, 'selection.json')),
        'capture_report_path': CAPTURE_REPORT, 'capture_report_sha256': sha(ordinary(root, CAPTURE_REPORT)),
        'render_probe_report_path': PROBE_REPORT, 'render_probe_report_sha256': sha(ordinary(root, PROBE_REPORT)),
        'commands': list(commands), 'elapsed_seconds': time.perf_counter() - capture_started,
        'payload_files_sha256': capture_snapshot(root),
        'handoff_scope': 'All immutable inputs and 480 native verified images; dataset assembly and learning are pending.',
    }
    publish(root / READY, ready)
    validate_capture_ready(root, device, original)
    print('STEP72_CAPTURE_READY ' + str(root / READY), flush=True)
    return ready


def learning_stage(root, device, original, commands, state, *, ready, runtime=None):
    """One shared learning/evaluation tail for local and transferred captures."""
    output = root / 'results'
    ready_sha = sha(ordinary(root, READY))
    publish(output / 'learning_started.json', {
        'schema': 'dancemotion.step72.learning_started.v1', 'started_utc': utc_now(),
        'host': host_identity(root), 'device': device,
        'capture_ready_path': READY, 'capture_ready_sha256': ready_sha,
        'capture_host': ready['capture_host'], 'capture_handoff_consumed_without_rerender': True})
    state['active_stage'] = 'learning_environment'
    if runtime is None:
        runtime = environment(device)
    publish(output / 'environment.json', runtime)
    state['active_stage'] = 'dataset_binding'
    from dm72_dataset import build_dataset
    build_dataset(root)
    from dm72_learning import bind_reference, validate_dataset, freeze_schedule
    reference = bind_reference(root)
    dataset = validate_dataset(root, reference)
    _, schedule_sha = freeze_schedule(root, dataset)
    print('STEP72_DATASET_AND_SCHEDULE_FROZEN batches_per_branch=2000 exposures_per_branch=40000', flush=True)
    for branch in ('narrow', 'broad'):
        state['active_stage'] = 'training_' + branch
        commands.append(execute(root, [sys.executable, '-B', str(root / 'dm72_worker.py'),
                '--root', str(root), '--branch', branch, '--device', device], output / (branch + '.log')))
    state['active_stage'] = 'separate_checkpoint_evaluation'
    commands.append(execute(root, [sys.executable, '-B', str(root / 'dm72_verify.py'),
            '--root', str(root), '--device', device], output / 'verification.log'))
    verified = read(root, 'results/verification.json')
    require(verified['status'] == 'STEP72_FINAL_COMPARISON_VERIFIED'
            and verified['execution_complete'] is True, 'Final verification did not complete')
    state['active_stage'] = 'review'
    from dm72_review import write_review
    review = write_review(root)
    require(package_check(root) == original, 'Immutable inputs changed during learning or evaluation')
    require(sha(output / 'schedule.json') == schedule_sha, 'Frozen schedule changed')
    require(sha(ordinary(root, READY)) == ready_sha, 'Capture handoff receipt changed')
    check_capture_snapshot(root, ready, exact_inventory=False)
    publish(output / 'run_report.json', {
        'schema': 'dancemotion.step72.run_report.v1', 'status': 'STEP72_COVERAGE_COMPARISON_COMPLETE',
        'execution_complete': True, 'automatic_model_promotion': False,
        'device': device, 'device_scope': 'Learning and separate checkpoint evaluation only',
        'images_rendered': 480, 'capture_host': ready['capture_host'],
        'learning_host': host_identity(root),
        'capture_ready_path': READY, 'capture_ready_sha256': ready_sha,
        'capture_stage_elapsed_seconds': ready['elapsed_seconds'],
        'native_graphics_report': PROBE_REPORT,
        'training_updates_per_branch': 2000, 'image_exposures_per_branch': 40000,
        'historical_fit_goal_results_unchanged': True,
        'comparisons': verified['comparisons'], 'verification_sha256': sha(output / 'verification.json'),
        'dataset_sha256': sha(root / 'dataset.json'), 'schedule_sha256': schedule_sha,
        'immutable_input_manifest_sha256': original['manifest_sha256'], 'all_immutable_inputs_unchanged': True,
        'all_capture_handoff_files_unchanged': True,
        'review': str(Path(review).relative_to(root)), 'commands': commands,
        'elapsed_seconds_before_archive': time.perf_counter() - state['started'],
        'elapsed_scope': 'This driver invocation; capture duration is also reported separately.',
        'archive_policy': 'Every regular file and directory inside this run, including original capture-host proof; external Python/Blender installations described in runtime receipts.'})
    state['active_stage'] = 'full_return_archive'
    archive_finished(root, failure=False)
    print('STEP72_COVERAGE_COMPARISON_COMPLETE', flush=True)
    print('STEP72_REVIEW ' + str(review), flush=True)


def run(device, blender_argument, *, stage='all'):
    root = Path(__file__).resolve().parent
    require(stage in ('all', 'capture', 'learn') and device in ('cpu', 'cuda:0'), 'Unknown stage or device')
    require(stage != 'learn' or blender_argument is None, 'Learning consumes completed capture; no Blender argument is used')
    output = root / 'results'
    original = package_check(root)
    if stage == 'learn':
        require(output.is_dir() and not output.is_symlink() and (root / READY).is_file(),
                'Learning requires the verified completed capture handoff')
        for name in ('dataset.json', 'results/learning_started.json', 'results/environment.json',
                     'results/schedule.json', 'results/narrow', 'results/broad', 'results/verification.json',
                     'results/evaluation', 'results/run_report.json', 'results/failure.json'):
            require(not (root / name).exists() and not (root / name).is_symlink(),
                    'Learning outputs already exist; preserve this run: ' + name)
    else:
        require(not output.exists() and not output.is_symlink() and not (root / 'dataset.json').exists(),
                'This run already has outputs. Preserve it and use a new output directory')
        output.mkdir(exist_ok=False)
    commands = []
    state = {'active_stage': 'capture_handoff_validation' if stage == 'learn' else 'environment',
             'started': time.perf_counter()}
    try:
        runtime = None
        if stage == 'learn':
            ready = validate_capture_ready(root, device, original)
            commands.extend(ready['commands'])
        else:
            publish(output / 'started.json', {
                'schema': 'dancemotion.step72.started.v1', 'started_utc': utc_now(),
                'device': device, 'device_scope': 'Intended learning device; capture graphics checked separately',
                'driver_stage': stage, 'immutable_manifest_sha256': original['manifest_sha256'],
                'process_id': os.getpid(), 'runtime_downloads_are_outside_run': True})
            # The original combined entry point still fails on an unusable learning
            # environment before investing in a full capture. Capture-only never
            # imports those dependencies or attempts a CUDA operation.
            if stage == 'all':
                runtime = environment(device)
            ready = capture_stage(root, device, blender_argument, original, commands, state)
            if stage == 'capture':
                return 0
        learning_stage(root, device, original, commands, state, ready=ready, runtime=runtime)
        return 0
    except (Exception, KeyboardInterrupt) as error:
        try:
            publish(output / 'failure.json', {
                'schema': 'dancemotion.step72.failure.v1', 'status': 'STEP72_FAILED',
                'driver_stage': stage, 'active_stage': state['active_stage'],
                'error_type': type(error).__name__, 'error': str(error),
                'traceback': traceback.format_exc(), 'commands_completed': commands,
                'partial_outputs_preserved': True, 'automatic_retry': False,
                'elapsed_seconds': time.perf_counter() - state['started']})
        except Exception as secondary:
            print('STEP72_FAILURE_RECEIPT_ERROR ' + str(secondary), file=sys.stderr, flush=True)
        try:
            archive_finished(root, failure=True)
        except Exception as secondary:
            print('STEP72_FAILURE_ARCHIVE_ERROR ' + str(secondary), file=sys.stderr, flush=True)
            print('STEP72_PRESERVED_RUN ' + str(root), file=sys.stderr, flush=True)
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=('all', 'capture', 'learn'), default='all')
    p.add_argument('--device', required=True, choices=('cpu', 'cuda:0'))
    p.add_argument('--blender')
    args = p.parse_args()
    try:
        return run(args.device, args.blender, stage=args.stage)
    except (Exception, KeyboardInterrupt) as error:
        print('STEP72_RUN_STOP ' + str(error), file=sys.stderr, flush=True)
        return 130 if isinstance(error, KeyboardInterrupt) else 1


if __name__ == '__main__':
    raise SystemExit(main())
