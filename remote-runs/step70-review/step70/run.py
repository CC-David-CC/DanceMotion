#!/usr/bin/env python3
"""Own two fixed-budget branches, fresh verification and a complete run archive."""
from __future__ import annotations

import argparse
import importlib
import os
from pathlib import Path
import platform
import selectors
import shlex
import signal
import subprocess
import sys
import time
import traceback

sys.dont_write_bytecode = True
from archive_run import create_archive
from bundle_io import (encoded, files_under, normalize_device, package_check,
                       publish, read, require, sha)

HERE = Path(__file__).resolve().parent
CHILD_DEADLINE_SECONDS = 90 * 60
STATUS = 'PAIRED_LEARNING_RATE_DIAGNOSTIC_COMPLETE'
BRANCHES = ('control', 'lower_lr')


class EnvironmentBlocked(RuntimeError):
    pass


def probe_environment(device):
    """Inspect only the requested interpreter, dependencies and chosen device."""
    result = {'schema': 'dancemotion.step70.environment.v1', 'requested_device': device,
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
    result['status'] = 'STEP70_ENVIRONMENT_READY' if result['ready'] else 'STEP70_ENVIRONMENT_BLOCKED'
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
    print('STEP70_EXECUTE ' + ' '.join(command), flush=True)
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
                        print('STEP70_CHILD_RUNNING elapsed=' + str(round(time.monotonic() - started)) + 's', flush=True)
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
            print('STEP70_PROCESS_RECEIPT_ERROR ' + type(error).__name__ + ': ' + str(error), file=sys.stderr, flush=True)
        if cleanup_error is not None:
            if primary is None:
                raise cleanup_error
            print('STEP70_CHILD_CLEANUP_ERROR ' + str(cleanup_error), file=sys.stderr, flush=True)
    require(receipt['child_exit_observed'] and receipt['returncode'] == 0, 'Successful owned child exit was not observed')
    return receipt


def print_archive_receipt(receipt, root, *, successful):
    label = 'STEP70_FULL_ARCHIVE_CREATED' if successful else 'STEP70_FAILURE_FULL_ARCHIVE_CREATED'
    print(label + ' ' + receipt['archive'], flush=True)
    print('STEP70_ARCHIVE_SHA256 ' + receipt['sha256'], flush=True)
    print('STEP70_ARCHIVE_RECEIPT ' + encoded(receipt).decode('utf-8').strip(), flush=True)
    remote_archive = shlex.quote('llm-60:' + receipt['archive'])
    remote_verifier = shlex.quote('llm-60:' + str(root / 'archive_run.py'))
    local_directory = '"$HOME/Projects/DanceMotion/remote-runs"'
    local_archive = '"$HOME/Projects/DanceMotion/remote-runs/"' + shlex.quote(Path(receipt['archive']).name)
    print('Copy the archive to codiserver before llm-60 is cleared. On codiserver run:', flush=True)
    print('mkdir -p ' + local_directory, flush=True)
    print('scp ' + remote_archive + ' ' + remote_verifier + ' ' + local_directory + '/', flush=True)
    print('python3 -B "$HOME/Projects/DanceMotion/remote-runs/archive_run.py" verify ' + local_archive, flush=True)
    print('Compare the verifier SHA-256 with STEP70_ARCHIVE_SHA256 above.', flush=True)


def run(device):
    device = normalize_device(device)
    root = HERE
    results = root / 'results'
    success_archive = root.parent / (root.name + '_full.zip')
    failure_archive = root.parent / (root.name + '_failure_full.zip')
    owned = False
    before = None
    commands = []
    active_command = None
    archive_published = False
    stage = 'preflight'
    started = time.monotonic()
    try:
        require(not results.exists() and not results.is_symlink(),
                'Results already exist; preserve this run and choose a new --output directory')
        for path in (success_archive, failure_archive):
            require(not path.exists() and not path.is_symlink(),
                    'A full archive already exists; preserve this run: ' + str(path))
        before = package_check(root)
        results.mkdir(exist_ok=False)
        owned = True
        stage = 'environment_probe'
        environment = probe_environment(device)
        publish(results / 'environment.json', environment)
        print(environment['status'] + ' device=' + device + ' python=' + environment['python']['version'], flush=True)
        if not environment['ready']:
            raise EnvironmentBlocked(' ; '.join(environment['blocked_reasons']))
        branch_reports = {}
        for branch in BRANCHES:
            stage = 'branch_' + branch
            require(package_check(root) == before, 'Package/input/source checkpoint changed before branch launch')
            active_command = [sys.executable, '-B', str(root / 'dm70_worker.py'), '--runroot', str(root),
                              '--branch', branch, '--device', device]
            commands.append(execute(root, active_command, results / (branch + '.log')))
            active_command = None
            branch_report = read(results, branch + '/report.json')
            require(branch_report.get('status') == 'STEP70_BRANCH_COMPLETE',
                    'Missing or unsuccessful ' + branch + ' report')
            require(branch_report.get('branch') == branch, 'Branch report identity differs: ' + branch)
            require((results / branch / 'final.pt').is_file(), 'Final checkpoint is missing: ' + branch)
            branch_reports[branch] = branch_report
        stage = 'fresh_verification'
        require(package_check(root) == before, 'Package/input/source checkpoint changed before final verification')
        active_command = [sys.executable, '-B', str(root / 'dm70_verify.py'), '--runroot', str(root), '--device', device]
        commands.append(execute(root, active_command, results / 'verification.log'))
        active_command = None
        verification = read(results, 'verification.json')
        require(verification.get('status') == 'STEP70_PAIRED_CHECKPOINTS_VERIFIED',
                'Paired checkpoint verification did not complete')
        require(verification.get('common_start_verified') is True,
                'Common starting model/optimizer/input identity was not verified')
        require(verification.get('strict_runtime_match') is True,
                'Current branch and verification runtimes did not match')
        require(set(verification.get('branches', {})) == set(BRANCHES), 'Verifier branch inventory differs')
        fit_outcomes = {}
        for branch in BRANCHES:
            outcome = verification['branches'][branch].get('fit_goal_met')
            require(type(outcome) is bool, 'Verifier did not publish a boolean fit outcome: ' + branch)
            fit_outcomes[branch] = outcome
        after = package_check(root)
        require(after == before, 'Immutable inputs/package/source checkpoint changed during execution')
        report = {
            'schema': 'dancemotion.step70.run.v1', 'status': STATUS,
            'fit_goal_met': fit_outcomes,
            'scope': 'Two fixed 2,000-update continuations of the same original Step69 checkpoint on the same 20 images.',
            'independent_generalization_test': False, 'dataset_split_assignment': 'unassigned',
            'source_step69_fit_goal_met': False, 'source_training_approval_changed': False,
            'winner_selected': False, 'requested_device': device,
            'environment': environment, 'commands': commands, 'branch_reports': branch_reports,
            'immutable_before': before, 'immutable_after': after, 'all_bound_files_unchanged': True,
            'verification': verification,
            'final_checkpoint_sha256': {branch: sha(results / branch / 'final.pt') for branch in BRANCHES},
            'validation_file': {'path': 'validation.json', 'sha256': sha(root / 'validation.json')},
            'full_archive_destination': str(success_archive),
            'archive_completion_receipt': 'Printed after complete archive publication and verification; no source file is written afterward.',
        }
        stage = 'review'
        review = importlib.import_module('dm70_review')
        review.write_review(root, report)
        require((results / 'index.html').is_file(), 'Review page was not written')
        require(package_check(root) == before, 'Review changed immutable files')
        report['output_sha256'] = {name: sha(path) for name, path in files_under(results).items()}
        report['elapsed_seconds_before_full_archive'] = time.monotonic() - started
        publish(results / 'run_report.json', report)
        stage = 'full_archive'
        receipt = create_archive(root, success_archive)
        archive_published = True
        # The source is frozen now: every later action only writes to the console.
        print(STATUS, flush=True)
        for branch in BRANCHES:
            print('STEP70_FIT_GOAL_MET branch=' + branch + ' ' + str(fit_outcomes[branch]).lower(), flush=True)
        print('STEP70_REPORT ' + str(results / 'run_report.json'), flush=True)
        print('STEP70_REVIEW ' + str(results / 'index.html'), flush=True)
        print_archive_receipt(receipt, root, successful=True)
        print('Return the complete ZIP and your overlay observations. These fit outcomes measure reused images only.', flush=True)
        return 0
    except (Exception, KeyboardInterrupt) as error:
        if owned and not archive_published:
            status = 'STEP70_ENVIRONMENT_BLOCKED' if isinstance(error, EnvironmentBlocked) else 'STEP70_EXECUTION_FAILED'
            failure = {
                'schema': 'dancemotion.step70.failure.v1', 'status': status, 'stage': stage,
                'error_type': type(error).__name__, 'error': str(error), 'traceback': traceback.format_exc(),
                'active_command': active_command, 'commands_completed': commands,
                'immutable_before': before, 'partial_outputs_preserved': True,
                'automatic_retry': False, 'automatic_device_fallback': False,
                'elapsed_seconds': time.monotonic() - started,
            }
            try:
                failure['immutable_after'] = package_check(root)
                failure['all_bound_files_unchanged'] = failure['immutable_after'] == before
            except Exception as check_error:
                failure['all_bound_files_unchanged'] = False
                failure['binding_check_error'] = type(check_error).__name__ + ': ' + str(check_error)
            try:
                publish(results / 'failure.json', failure)
            except BaseException as secondary:
                print('STEP70_FAILURE_REPORT_ERROR ' + type(secondary).__name__ + ': ' + str(secondary),
                      file=sys.stderr, flush=True)
            try:
                receipt = create_archive(root, failure_archive)
                print_archive_receipt(receipt, root, successful=False)
            except BaseException as secondary:
                print('STEP70_FAILURE_PACKAGING_ERROR ' + type(secondary).__name__ + ': ' + str(secondary),
                      file=sys.stderr, flush=True)
            print('STEP70_EVIDENCE_DIRECTORY ' + str(results), flush=True)
        elif archive_published:
            print('STEP70_FULL_ARCHIVE_PRESERVED ' + str(success_archive), file=sys.stderr, flush=True)
        else:
            print('STEP70_PREFLIGHT_STOP no_new_result_directory_created', flush=True)
        print('STEP70_STOP ' + type(error).__name__ + ': ' + str(error), file=sys.stderr, flush=True)
        return 130 if isinstance(error, KeyboardInterrupt) else 2 if isinstance(error, EnvironmentBlocked) else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', required=True, help='cpu or cuda:0; no automatic fallback')
    args = parser.parse_args()
    try:
        raise SystemExit(run(args.device))
    except ValueError as error:
        parser.error(str(error))


