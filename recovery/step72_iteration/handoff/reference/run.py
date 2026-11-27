#!/usr/bin/env python3
"""Own the first fit, fresh-process resume, verification and return handoff."""
from __future__ import annotations

import argparse
import importlib
import os
from pathlib import Path
import platform
import selectors
import signal
import subprocess
import sys
import time
import traceback

sys.dont_write_bytecode = True
from dm69_io import (FAILURE_RETURN, SUCCESS_RETURN, create_return, files_under,
                     normalize_device, package_check, publish, read, require, sha)

HERE = Path(__file__).resolve().parent
CHILD_DEADLINE_SECONDS = 90 * 60
STATUS = 'IMAGE_OVERFIT_DIAGNOSTIC_COMPLETE'


class EnvironmentBlocked(RuntimeError):
    pass


def probe_environment(device):
    """Inspect only the requested interpreter, dependencies and chosen device."""
    result = {'schema': 'dancemotion.step69.environment.v1', 'requested_device': device,
              'python': {'executable': sys.executable, 'version': platform.python_version()},
              'packages': {}, 'device': None, 'blocked_reasons': []}
    modules = {}
    for name in ('numpy', 'PIL', 'torch'):
        try:
            modules[name] = importlib.import_module(name)
            result['packages'][name] = str(modules[name].__version__)
        except Exception as error:
            result['blocked_reasons'].append(name + ': ' + type(error).__name__ + ': ' + str(error))
    if 'torch' in modules:
        torch = modules['torch']
        try:
            result['torch_cuda_build'] = torch.version.cuda
            if device == 'cpu':
                result['device'] = {'type': 'cpu', 'explicitly_requested': True}
            else:
                index = int(device.split(':')[1])
                require(torch.cuda.is_available(), 'CUDA is unavailable in this interpreter; no CPU fallback was attempted')
                count = torch.cuda.device_count()
                require(index < count, 'Requested ' + device + ' but only ' + str(count) + ' CUDA device(s) are visible')
                properties = torch.cuda.get_device_properties(index)
                result['device'] = {'type': 'cuda', 'index': index, 'name': properties.name,
                                    'total_memory_bytes': properties.total_memory,
                                    'compute_capability': [properties.major, properties.minor]}
        except Exception as error:
            result['blocked_reasons'].append(type(error).__name__ + ': ' + str(error))
    result['ready'] = not result['blocked_reasons']
    result['status'] = 'STEP69_ENVIRONMENT_READY' if result['ready'] else 'STEP69_ENVIRONMENT_BLOCKED'
    return result


def stop_child(process):
    """Terminate the process group created for this one owned child."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=5)
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=5)


def execute(root, command, log_path, *, timeout_seconds=CHILD_DEADLINE_SECONDS):
    """Observe each child exit and preserve its log/receipt on every outcome."""
    command = [str(value) for value in command]
    print('STEP69_EXECUTE ' + ' '.join(command), flush=True)
    started = last_message = time.monotonic()
    process = None
    primary = None
    try:
        with log_path.open('xb') as log:
            process = subprocess.Popen(command, cwd=root, start_new_session=True,
                                       env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'},
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0)
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                while selector.get_map():
                    remaining = timeout_seconds - (time.monotonic() - started)
                    if remaining <= 0:
                        raise TimeoutError('Owned child exceeded its ' + str(timeout_seconds) + '-second deadline')
                    for key, _ in selector.select(timeout=min(15, remaining)):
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
                        print('STEP69_CHILD_RUNNING elapsed=' + str(round(time.monotonic() - started)) + 's', flush=True)
                        last_message = time.monotonic()
            remaining = timeout_seconds - (time.monotonic() - started)
            if remaining <= 0:
                raise TimeoutError('Owned child exceeded its deadline before exit was observed')
            code = process.wait(timeout=remaining)
            if code != 0:
                raise subprocess.CalledProcessError(code, command)
    except BaseException as error:
        primary = error
        raise
    finally:
        cleanup_error = None
        if process is not None:
            try:
                if primary is not None or process.poll() is None:
                    stop_child(process)
            except BaseException as error:
                cleanup_error = error
            if process.stdout is not None:
                process.stdout.close()
        receipt = {'command': command, 'log': log_path.relative_to(root).as_posix(),
                   'child_started': process is not None,
                   'returncode': process.returncode if process is not None else None,
                   'child_exit_observed': process is not None and process.poll() is not None,
                   'elapsed_seconds': time.monotonic() - started, 'deadline_seconds': timeout_seconds,
                   'error_type': type(primary).__name__ if primary is not None else None,
                   'cleanup_error': str(cleanup_error) if cleanup_error is not None else None}
        try:
            publish(log_path.with_suffix('.process.json'), receipt)
        except BaseException as error:
            if primary is None:
                raise
            print('STEP69_PROCESS_RECEIPT_ERROR ' + type(error).__name__ + ': ' + str(error), file=sys.stderr, flush=True)
        if cleanup_error is not None:
            if primary is None:
                raise cleanup_error
            print('STEP69_CHILD_CLEANUP_ERROR ' + str(cleanup_error), file=sys.stderr, flush=True)
    require(receipt['child_exit_observed'] and receipt['returncode'] == 0, 'Successful owned child exit was not observed')
    return receipt


def run(device):
    device = normalize_device(device)
    root = HERE
    results = root / 'results'
    owned = False
    before = None
    commands = []
    active_command = None
    started = time.monotonic()
    try:
        require(not results.exists() and not results.is_symlink(), 'Results already exist; preserve this run and choose a new --output directory')
        require(not any((root / name).exists() or (root / name).is_symlink() for name in (SUCCESS_RETURN, FAILURE_RETURN)),
                'A return archive already exists; preserve this run')
        before = package_check(root)
        results.mkdir(exist_ok=False)
        owned = True
        environment = probe_environment(device)
        publish(results / 'environment.json', environment)
        print(environment['status'] + ' device=' + device + ' python=' + environment['python']['version'], flush=True)
        if not environment['ready']:
            raise EnvironmentBlocked(' ; '.join(environment['blocked_reasons']))
        base = [sys.executable, '-B', str(root / 'dm69_train.py'), '--input', str(root / 'input'),
                '--output', str(results), '--device', device]
        for phase, expected in (('first', 'STEP69_FIRST_PHASE_COMPLETE'), ('resume', 'STEP69_RESUMED_PHASE_COMPLETE')):
            require(package_check(root) == before, 'Package/input binding changed before child launch')
            active_command = base + ['--phase', phase]
            commands.append(execute(root, active_command, results / (phase + '.log')))
            active_command = None
            require(read(results, phase + '_report.json')['status'] == expected, 'Missing or unsuccessful ' + phase + ' phase report')
        require(read(results, 'resume_check.json')['status'] == 'STEP69_CHECKPOINT_RESUME_VERIFIED',
                'Fresh-process checkpoint resume was not verified')
        require(package_check(root) == before, 'Package/input binding changed before final verification')
        active_command = [sys.executable, '-B', str(root / 'dm69_verify.py'), '--input', str(root / 'input'),
                          '--output', str(results), '--device', device]
        commands.append(execute(root, active_command, results / 'verification.log'))
        active_command = None
        verification = read(results, 'verification.json')
        require(verification['status'] == 'STEP69_FINAL_CHECKPOINT_VERIFIED', 'Final checkpoint verification did not complete')
        require(type(verification['fit_goal_met']) is bool, 'Verifier did not publish a boolean fit outcome')
        require((results / 'final.pt').is_file(), 'Final checkpoint is missing')
        after = package_check(root)
        require(after == before, 'Immutable inputs/package changed during execution')
        report = {
            'schema': 'dancemotion.step69.run.v1', 'status': STATUS,
            'fit_goal_met': verification['fit_goal_met'],
            'scope': 'Intentional fitting of the declared 20 existing images; a pipeline diagnostic with no independent test set.',
            'independent_generalization_test': False, 'dataset_split_assignment': 'unassigned',
            'source_training_approval_changed': False, 'requested_device': device,
            'environment': environment, 'commands': commands,
            'immutable_before': before, 'immutable_after': after, 'all_bound_files_unchanged': True,
            'verification': verification, 'final_checkpoint_sha256': sha(results / 'final.pt'),
            'validation_file': {'path': 'validation.json', 'sha256': sha(root / 'validation.json')},
            'elapsed_seconds': time.monotonic() - started,
        }
        review = importlib.import_module('dm69_review')
        review.write_review(root, report)
        require((results / 'index.html').is_file(), 'Review page was not written')
        require(package_check(root) == before, 'Review changed immutable files')
        report['output_sha256'] = {name: sha(path) for name, path in files_under(results).items()}
        publish(results / 'run_report.json', report)
        archive = create_return(root, successful=True, status=STATUS)
        print(STATUS, flush=True)
        print('STEP69_FIT_GOAL_MET ' + str(report['fit_goal_met']).lower(), flush=True)
        print('STEP69_REPORT ' + str(results / 'run_report.json'), flush=True)
        print('STEP69_REVIEW ' + str(results / 'index.html'), flush=True)
        print('STEP69_RETURN_PACKAGE_CREATED ' + str(archive), flush=True)
        print('Return this ZIP and your overlay observations. The fit outcome measures these reused images only.', flush=True)
        return 0
    except (Exception, KeyboardInterrupt) as error:
        if owned:
            status = 'STEP69_ENVIRONMENT_BLOCKED' if isinstance(error, EnvironmentBlocked) else 'STEP69_EXECUTION_FAILED'
            failure = {'schema': 'dancemotion.step69.failure.v1', 'status': status,
                       'error_type': type(error).__name__, 'error': str(error), 'traceback': traceback.format_exc(),
                       'active_command': active_command, 'commands_completed': commands,
                       'immutable_before': before, 'partial_outputs_preserved': True,
                       'automatic_retry': False, 'automatic_device_fallback': False,
                       'elapsed_seconds': time.monotonic() - started}
            try:
                failure['immutable_after'] = package_check(root)
                failure['all_bound_files_unchanged'] = failure['immutable_after'] == before
            except Exception as check_error:
                failure['all_bound_files_unchanged'] = False
                failure['binding_check_error'] = type(check_error).__name__ + ': ' + str(check_error)
            try:
                publish(results / 'failure.json', failure)
            except BaseException as secondary:
                print('STEP69_FAILURE_REPORT_ERROR ' + type(secondary).__name__ + ': ' + str(secondary), file=sys.stderr, flush=True)
            try:
                archive = create_return(root, successful=False, status=status)
                print('STEP69_FAILURE_RETURN_PACKAGE_CREATED ' + str(archive), flush=True)
            except BaseException as secondary:
                print('STEP69_FAILURE_PACKAGING_ERROR ' + type(secondary).__name__ + ': ' + str(secondary), file=sys.stderr, flush=True)
            print('STEP69_EVIDENCE_DIRECTORY ' + str(results), flush=True)
        else:
            print('STEP69_PREFLIGHT_STOP no_new_result_directory_created', flush=True)
        print('STEP69_STOP ' + type(error).__name__ + ': ' + str(error), file=sys.stderr, flush=True)
        return 130 if isinstance(error, KeyboardInterrupt) else 2 if isinstance(error, EnvironmentBlocked) else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', required=True, help='cpu or cuda:0; no automatic fallback')
    args = parser.parse_args()
    try:
        raise SystemExit(run(args.device))
    except ValueError as error:
        parser.error(str(error))
