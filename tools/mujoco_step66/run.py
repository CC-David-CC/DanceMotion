#!/usr/bin/env python3
"""Install the reviewed extraction and run one fixed, create-only native pilot."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import selectors
import signal
import subprocess
import sys
import time
import traceback

sys.dont_write_bytecode = True
from dm66_common import *
from dm66_install import current, install
from dm66_results import qualification, lineage, return_packet, verify_return_packet


def execute(root, command, environment, log_path):
    """Own the child process through interruption before packaging any streams."""
    print('STEP66_EXECUTE ' + ' '.join(command), flush=True)
    started = time.monotonic()
    last_message = started
    with log_path.open('xb') as log:
        process = subprocess.Popen(command, cwd=root, env=environment, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, start_new_session=True, bufsize=0)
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
                        print(f'STEP66_NATIVE_RUNNING elapsed={time.monotonic()-started:.0f}s; waiting for next native measurement', flush=True)
                        last_message = time.monotonic()
            returncode = process.wait()
            if returncode != 0:
                raise subprocess.CalledProcessError(returncode, command)
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            if process.stdout is not None:
                process.stdout.close()
            publish(log_path.parent / 'native_process.json', {
                'command': command, 'returncode': process.returncode,
                'child_exit_observed': process.poll() is not None,
                'elapsed_seconds': time.monotonic() - started,
            })
    return {'command': command, 'returncode': returncode, 'elapsed_seconds': time.monotonic() - started}


def finalized_trials(root):
    import dm66_reference as references
    result, errors = [], []
    for item in references.plan_trials():
        relative = WORK + '/' + item['label'] + '_evaluation.json'
        path = safe(root, relative)
        if path.is_file():
            raw = None
            try:
                raw = path.read_bytes()
                trial = strict(raw)
                require(isinstance(trial, dict) and trial.get('label') == item['label'],
                        'Finalized trial receipt identity differs')
                result.append(trial)
            except Exception as error:
                errors.append({'file': relative, 'observed_sha256': digest(raw) if raw is not None else None,
                               'error_type': type(error).__name__, 'error': str(error)})
    return result, errors


def run(root):
    raw_root = Path(root).expanduser()
    require(not raw_root.is_symlink(), 'Symlink project root refused')
    root = raw_root.resolve()
    require(root.is_dir() and HERE == root / PACKAGE, 'Run the installed ZIP in its existing project')
    owned = False
    command = None
    started = time.monotonic()
    try:
        package_files = package_check()
        for relative in (WORK, RETURN, FAILURE_RETURN):
            require(not safe(root, relative).exists(), 'Output already exists; preserve it: ' + relative)
        _, installed = current(root)
        verify_files(root, source_hashes(installed))
        prior = read(root, PRIOR_REPORT)
        plan = experiment_plan(prior)
        # Parse original integration rows now, before any source migration or run.
        baseline_records(root, prior)
        executable = root / 'tools/mujoco_step34/.venv/bin/python'
        require(executable.is_file() and os.access(executable, os.X_OK),
                'Existing tools/mujoco_step34/.venv/bin/python is required; no environment is installed by this package')
        environment = dict(os.environ)
        environment.update(PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1',
                           OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
        check_command = [str(executable), '-B', '-c',
            "import json,platform,mujoco,numpy; print(json.dumps({'python':platform.python_version(),'mujoco':mujoco.__version__,'numpy':numpy.__version__}))"]
        probe = subprocess.run(check_command, cwd=root, env=environment, capture_output=True,
                               text=True, check=True, timeout=60)
        runtime = strict(probe.stdout)
        require(runtime['mujoco'] == '3.14.0', 'Use the accepted MuJoCo 3.14.0 environment')
        receipt = install(root)
        require(package_check() == package_files, 'Package changed during preflight')
        out = safe(root, WORK)
        out.mkdir(parents=True, exist_ok=False)
        owned = True
        publish(out / 'plan.json', plan)
        publish(out / 'preflight.json', {
            'status': 'STEP66_NATIVE_PREFLIGHT_READY', 'runtime': runtime,
            'source_migration_receipt': INSTALL_RECEIPT,
            'step65_visual_approval': read(HERE, 'evidence/step65_visual_approval.json'),
            'dense_original_baselines_required': True, 'simulation_steps_at_this_point': 0,
        })
        print('STEP66_PLAN_CREATED trials=6 duration_each=14s maximum_integration_steps=126000 split=unassigned', flush=True)
        command = [str(executable), '-u', '-B', str(HERE / 'dm66_study.py'), '--project', str(root)]
        execution = execute(root, command, environment, out / 'native_execution.log')
        report = read(root, WORK + '/report.json')
        require(report['schema'] == SCHEMA and report['status'] == 'MOTION_QUALIFICATION_PILOT_EXECUTION_COMPLETE',
                'Native experiment did not publish its complete receipt')
        trials, receipt_errors = finalized_trials(root)
        require(not receipt_errors, 'Finalized trial receipt is unreadable or inconsistent')
        require(report['plan'] == plan == read(root, WORK + '/plan.json')
                and report['trials'] == trials, 'Finalized trials or frozen plan differ')
        require(report['outcome'] == qualification(trials, plan, prior)
                and read(root, WORK + '/lineage.json') == lineage(trials, plan, prior),
                'Native aggregate/lineage disagrees with separate-process review')
        require(report['simulation_steps'] == sum(t['integration_steps'] for t in trials)
                and report['inputs_unchanged'] is True, 'Native completion receipt differs')
        verify_files(root, source_hashes(True))
        require(current(root)[1] and package_check() == package_files, 'Inputs changed during native execution')
        publish(out / 'handoff.json', {
            'status': 'STEP66_AGGREGATE_REVIEW_COMPLETE', 'execution': execution,
            'native_report_sha256': digest(safe(root, WORK + '/report.json').read_bytes()),
            'elapsed_seconds': time.monotonic() - started,
            'physical_outcome': report['outcome']['status'],
            'automatic_promotion': False,
        })
        archive = safe(root, RETURN)
        return_packet(root, archive, trials)
        verify_return_packet(archive)
        print('MOTION_QUALIFICATION_PILOT_EXECUTION_COMPLETE', flush=True)
        print(report['outcome']['status'], flush=True)
        print('STEP66_RETURN_PACKAGE_CREATED ' + str(archive), flush=True)
        print('Next: return this ZIP and the final console lines. Physical failures remain part of the result.', flush=True)
        return 0
    except (Exception, KeyboardInterrupt) as error:
        if owned:
            out = safe(root, WORK)
            try:
                trials, receipt_errors = finalized_trials(root)
                publish(out / 'runner_failure.json', {
                    'schema': SCHEMA, 'status': 'STEP66_EXECUTION_OR_PUBLICATION_FAILED',
                    'error_type': type(error).__name__, 'error': str(error),
                    'traceback': traceback.format_exc(), 'partial_outputs_preserved': True,
                    'active_command': command, 'subprocess_returncode': getattr(error, 'returncode', None),
                    'trial_receipt_errors': receipt_errors,
                    'automatic_retry': False, 'elapsed_seconds': time.monotonic() - started,
                })
                archive = safe(root, FAILURE_RETURN)
                return_packet(root, archive, trials, failure=True)
                verify_return_packet(archive)
                print('STEP66_FAILURE_RETURN_PACKAGE_CREATED ' + str(archive), flush=True)
            except Exception as secondary:
                print('STEP66_FAILURE_EVIDENCE_DIRECTORY ' + str(out), flush=True)
                print('STEP66_FAILURE_PACKET_ERROR ' + str(secondary), file=sys.stderr, flush=True)
        else:
            print('STEP66_PREFLIGHT_STOP no_native_experiment_outputs_created', flush=True)
        print('STEP66_STOP ' + type(error).__name__ + ': ' + str(error), file=sys.stderr, flush=True)
        return 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True)
    raise SystemExit(run(parser.parse_args().project))
