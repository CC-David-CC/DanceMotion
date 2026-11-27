"""Own one transferred Step72 learning job across SSH disconnects.

Controller logs stay outside the scientific run. A permanent start receipt and
exclusive supervisor lock prevent a repeated launcher invocation from training
again. An interrupted supervisor is never treated as a completed experiment.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import traceback
from zipfile import ZipFile

sys.dont_write_bytecode = True
from archive_run import ordinary_absolute, strict_json, verify_archive

MARKER = 'STEP72_LAPTOP_JSON '
SCHEMA = 'dancemotion.step72.remote_job.v1'
BLOCK = 1024 * 1024
LOG_CHUNK = 128 * 1024
STARTUP_SECONDS = 60


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(BLOCK), b''):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    path = ordinary_absolute(path)
    require(path.is_file(), 'Missing ordinary receipt: ' + str(path))
    return strict_json(path.read_bytes())


def publish(path, value, *, replace=False):
    path = ordinary_absolute(path)
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    fd, name = tempfile.mkstemp(prefix='.job-', dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            os.replace(temporary, path)
        else:
            os.link(temporary, path, follow_symlinks=False)
        directory = os.open(path.parent, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def lock(path, *, blocking=True):
    path = ordinary_absolute(path)
    fd = os.open(path, os.O_RDWR | os.O_CREAT | getattr(os, 'O_NOFOLLOW', 0), 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        yield
    finally:
        os.close(fd)


def locked(path):
    path = ordinary_absolute(path)
    if not path.exists():
        return False
    try:
        with lock(path, blocking=False):
            return False
    except BlockingIOError:
        return True


def stage_path(value):
    stage = ordinary_absolute(value)
    require(stage.is_dir(), 'Missing launcher-owned remote stage: ' + str(stage))
    return stage


def learning_python():
    return Path.home() / 'Projects/character-workshop/ComfyUI/.venv/bin/python'


ENVIRONMENT_PROBE = r'''import json,platform,sys
import numpy as np
import PIL
import torch
if torch.__version__.split('+')[0] != '2.14.1':
    raise RuntimeError('Step72 requires PyTorch 2.14.1')
if np.__version__ != '2.5.4' or PIL.__version__ != '13.0.0':
    raise RuntimeError('Step72 requires NumPy 2.5.4 and Pillow 13.0.0')
if not torch.cuda.is_available():
    raise RuntimeError('cuda:0 is unavailable; there is no CPU fallback')
t = torch.tensor([1.,2.,3.],device='cuda:0')
if float((t*t).sum().item()) != 14.:
    raise RuntimeError('CUDA arithmetic probe failed')
torch.cuda.synchronize()
p = torch.cuda.get_device_properties(0)
print('STEP72_LAPTOP_JSON '+json.dumps({'python':sys.version,'executable':sys.executable,
 'hostname':platform.node(),'torch':torch.__version__,'numpy':np.__version__,
 'pillow':PIL.__version__,'cuda_runtime':torch.version.cuda,'cuda_device':p.name,
 'total_memory_bytes':p.total_memory,'cuda_arithmetic_probe_passed':True}))
'''


def preflight():
    require(platform.system() == 'Linux', 'The llm-60 controller requires Linux')
    python = learning_python()
    require(python.is_file() and os.access(python, os.X_OK),
            'Existing ComfyUI Python was not found: ' + str(python))
    result = subprocess.run([str(python), '-B', '-c', ENVIRONMENT_PROBE],
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, timeout=120,
                            env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
    records = [line[len(MARKER):] for line in result.stdout.splitlines() if line.startswith(MARKER)]
    require(result.returncode == 0 and len(records) == 1,
            'Remote learning preflight failed:\n' + result.stdout[-16000:])
    free = shutil.disk_usage(Path.home()).free
    require(free >= 4 * 1024**3, 'At least 4 GiB free disk is required before this job')
    return {'schema': SCHEMA, 'ok': True, 'state': 'preflight_ok', 'home': str(Path.home()),
            'python': str(python), 'hostname': platform.node(), 'disk_free_bytes': free,
            'environment': strict_json(records[0]), 'checked_at': now(),
            'blender_required_on_learning_host': False}


def transfer_record(stage, expected_sha):
    transfer = read_json(stage / 'transfer.json')
    require(isinstance(transfer, dict), 'Transfer description must be an object')
    name = transfer.get('run_basename')
    require(isinstance(name, str) and re.fullmatch(r'step72[A-Za-z0-9_.-]*', name),
            'Invalid Step72 capture run name')
    require(transfer.get('session_id') == stage.name == name, 'Remote session identity differs')
    for field in ('capture_sha256', 'scientific_manifest_sha256', 'capture_ready_sha256'):
        require(isinstance(transfer.get(field), str)
                and re.fullmatch('[0-9a-f]{64}', transfer[field]), 'Invalid ' + field)
    require(transfer['capture_sha256'] == expected_sha, 'Transfer/caller capture hashes differ')
    return transfer


def extracted_package_binding(root, transfer):
    manifest_path = root / 'SHA256SUMS.json'
    require(sha(manifest_path) == transfer['scientific_manifest_sha256'],
            'Transferred scientific input manifest differs')
    manifest = read_json(manifest_path)
    require(isinstance(manifest, dict) and {'run.py', 'dm72_io.py', 'archive_run.py'} <= set(manifest),
            'Transferred scientific input manifest is incomplete')
    for name, expected in manifest.items():
        require(isinstance(name, str), 'Immutable input path must be text')
        relative = Path(name)
        require(not relative.is_absolute() and relative.as_posix() == name
                and all(p not in ('', '.', '..') for p in name.split('/'))
                and '\\' not in name and '\0' not in name, 'Unsafe immutable input path')
        require(sha(ordinary_absolute(root / name)) == expected, 'Transferred immutable input differs: ' + name)
    require(sha(root / 'results/capture_ready.json') == transfer['capture_ready_sha256'],
            'Transferred capture completion receipt differs')


def extract_capture(archive, destination, manifest):
    """Extract a fully verified inventory into a new, unpublished directory."""
    require(not destination.exists() and not destination.is_symlink(),
            'Preserve the existing remote extraction: ' + str(destination))
    destination.mkdir(mode=0o700)
    with ZipFile(archive) as source:
        for name in sorted(manifest['directories'], key=lambda x: (len(Path(x).parts), x)):
            (destination / name).mkdir(mode=0o700, exist_ok=False)
        for name, row in manifest['files'].items():
            path = destination / name
            digest, size = hashlib.sha256(), 0
            with source.open(name) as src, path.open('xb') as dst:
                for block in iter(lambda: src.read(BLOCK), b''):
                    dst.write(block)
                    digest.update(block)
                    size += len(block)
                dst.flush()
                os.fsync(dst.fileno())
            require(size == row['bytes'] and digest.hexdigest() == row['sha256'],
                    'Capture archive changed during extraction: ' + name)
            path.chmod(row['mode'] & 0o777)
        for name in sorted(manifest['directories'], key=lambda x: (-len(Path(x).parts), x)):
            (destination / name).chmod(manifest['directories'][name]['mode'] & 0o777)


def prepared_record(stage):
    prepared = read_json(stage / 'run/prepared.json')
    require(prepared.get('schema') == SCHEMA and prepared.get('state') == 'prepared', 'Invalid prepared receipt')
    transfer = transfer_record(stage, prepared['capture_sha256'])
    require(sha(stage / 'transfer.json') == prepared['transfer_sha256'], 'Transfer description changed after preparation')
    require(prepared['run'] == str(stage / 'run' / transfer['run_basename']), 'Prepared run location changed')
    require(prepared['scientific_manifest_sha256'] == transfer['scientific_manifest_sha256'],
            'Prepared scientific manifest binding changed')
    return prepared


def prepare(stage, expected_sha, *, python=None):
    """python is dependency injection for controlled tests; CLI uses the fixed venv."""
    stage = stage_path(stage)
    with lock(stage / 'control.lock'):
        if (stage / 'run/prepared.json').exists():
            previous = prepared_record(stage)
            require(previous['capture_sha256'] == expected_sha, 'Cannot replace a prepared capture')
            return previous
        require(not (stage / 'started.json').exists() and not (stage / 'finished.json').exists(),
                'This remote session has already started or stopped; it is preserved')
        transfer = transfer_record(stage, expected_sha)
        archive = stage / 'capture_full.zip'
        verified = verify_archive(archive)
        require(verified['sha256'] == expected_sha and verified['run_basename'] == transfer['run_basename'],
                'Transferred full capture archive does not match its handoff')
        with ZipFile(archive) as source:
            manifest = strict_json(source.read('archive_manifest.json'))
        python = learning_python() if python is None else Path(python)
        require(python.is_file() and os.access(python, os.X_OK), 'Learning Python is unavailable: ' + str(python))
        required_space = 2 * verified['payload_bytes'] + 2 * 1024**3
        require(shutil.disk_usage(stage).free >= required_space,
                'Insufficient remote disk for extraction, learning outputs and a complete return archive')
        final, temporary = stage / 'run', stage / 'run.preparing'
        require(not final.exists() and not final.is_symlink(), 'An uncommitted final run directory is preserved')
        extract_capture(archive, temporary, manifest)
        root = temporary / transfer['run_basename']
        extracted_package_binding(root, transfer)
        require(sha(archive) == expected_sha, 'Capture archive changed during preparation')
        prepared = {'schema': SCHEMA, 'state': 'prepared', 'session_id': stage.name,
                    'prepared_at': now(), 'run': str(final / transfer['run_basename']), 'python': str(python),
                    'capture_sha256': expected_sha, 'capture_verification': verified,
                    'transfer_sha256': sha(stage / 'transfer.json'),
                    'scientific_manifest_sha256': transfer['scientific_manifest_sha256'],
                    'historical_capture_paths_preserved': True,
                    'blender_required_on_learning_host': False}
        # The complete validated tree and its receipt become visible together.
        # This receipt is a sibling of the scientific root, outside its hash inventory.
        publish(temporary / 'prepared.json', prepared)
        os.rename(temporary, final)
        directory = os.open(stage, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        return prepared


def identity(pid):
    try:
        value = Path('/proc/' + str(pid) + '/stat').read_text()
        fields = value[value.rfind(')') + 2:].split()
        if fields[0] == 'Z':
            return None
        return {'pid': pid, 'start_ticks': int(fields[19]),
                'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip()}
    except (FileNotFoundError, ProcessLookupError):
        return None


def start(stage):
    stage = stage_path(stage)
    with lock(stage / 'control.lock'):
        prepared_record(stage)
        if (stage / 'finished.json').exists() or (stage / 'started.json').exists() or locked(stage / 'job.lock'):
            return status(stage, 0)
        if (stage / 'spawn.json').exists():
            return status(stage, 0)
        with ordinary_absolute(stage / 'remote-console.log').open('ab', buffering=0) as log:
            process = subprocess.Popen([sys.executable, '-B', str(Path(__file__).resolve()),
                                        'supervise', '--stage', str(stage)],
                                       cwd=stage, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True, close_fds=True,
                                       env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONUNBUFFERED': '1'})
        publish(stage / 'spawn.json', {'schema': SCHEMA, 'requested_at': now(),
                                      'supervisor_pid': process.pid,
                                      'process': identity(process.pid)})
        return {'schema': SCHEMA, 'state': 'starting', 'terminal': False,
                'session_id': stage.name, 'stage': str(stage), 'supervisor_pid': process.pid}


def verified_return(root, returncode):
    """Accept exactly one archive already produced by the scientific stage."""
    candidates = [root.parent / (root.name + suffix) for suffix in ('_full.zip', '_failure_full.zip')]
    candidates = [path for path in candidates if path.exists()]
    require(len(candidates) == 1, 'Expected exactly one scientific full archive; found ' + str(len(candidates)))
    path = candidates[0]
    verified = verify_archive(path)
    require(verified['run_basename'] == root.name, 'Return archive belongs to another run')
    sidecar = ordinary_absolute(str(path) + '.sha256')
    expected = verified['sha256'] + '  ' + path.name + '\n'
    require(sidecar.is_file() and sidecar.read_text(encoding='ascii') == expected,
            'Scientific return archive checksum sidecar differs or is absent')
    complete = False
    with ZipFile(path) as source:
        report_path = root.name + '/results/run_report.json'
        if report_path in source.namelist():
            report = strict_json(source.read(report_path))
            complete = (report.get('status') == 'STEP72_COVERAGE_COMPARISON_COMPLETE'
                        and report.get('execution_complete') is True)
    if returncode == 0:
        require(complete and path.name == root.name + '_full.zip',
                'Learning exited successfully without a verified complete run report')
    else:
        require(path.name == root.name + '_failure_full.zip',
                'Nonzero learning exit has no matching scientific failure archive')
    return {'path': str(path), 'sidecar': str(sidecar), **{k: v for k, v in verified.items() if k != 'archive'}}, complete


def supervise(stage):
    stage = stage_path(stage)
    try:
        with lock(stage / 'job.lock', blocking=False):
            if (stage / 'finished.json').exists() or (stage / 'started.json').exists():
                return 0
            process, root, returncode, failure, archives = None, None, None, None, []
            signal.signal(signal.SIGHUP, signal.SIG_IGN)
            try:
                prepared = prepared_record(stage)
                root = ordinary_absolute(prepared['run'])
                command = [prepared['python'], '-B', str(root / 'run.py'), '--stage', 'learn', '--device', 'cuda:0']
                publish(stage / 'started.json', {'schema': SCHEMA, 'session_id': stage.name,
                        'started_at': now(), 'supervisor': identity(os.getpid()), 'command': command,
                        'transfer_sha256': prepared['transfer_sha256'],
                        'scientific_manifest_sha256': prepared['scientific_manifest_sha256'],
                        'automatic_retraining': False})
                print('STEP72_REMOTE_LEARNING_STARTED ' + str(root), flush=True)
                process = subprocess.Popen(command, cwd=root, stdin=subprocess.DEVNULL,
                        start_new_session=True, close_fds=True,
                        env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONUNBUFFERED': '1'})
                publish(stage / 'learning_process.json', {'schema': SCHEMA, 'process': identity(process.pid),
                                                          'command': command, 'started_at': now()})
                returncode = process.wait()
                # A signal-killed leader can leave workers in separate sessions.
                # Never synthesize a new archive or assume their quiescence.
                require(returncode >= 0, 'Learning leader died by signal; descendant state is uncertain')
                row, complete = verified_return(root, returncode)
                archives = [row]
                if returncode != 0:
                    failure = {'type': 'LearningStageFailed', 'message': 'Learning stage exited ' + str(returncode)}
            except (Exception, KeyboardInterrupt) as error:
                failure = {'type': type(error).__name__, 'message': str(error), 'traceback': traceback.format_exc()}
                complete = False
                # If startup/receipt publication failed while the child remains
                # alive, retain uncertainty. Do not cancel or restart it.
                if process is not None and process.poll() is None:
                    print('STEP72_REMOTE_SUPERVISOR_UNCERTAIN ' + str(error), flush=True)
                    return 1
            state = 'complete' if archives and returncode == 0 and complete else ('failed' if archives else 'failed_no_archive')
            result = {'schema': SCHEMA, 'state': state, 'terminal': True,
                      'session_id': stage.name, 'execution_complete': state == 'complete',
                      'finished_at': now(), 'returncode': returncode, 'error': failure,
                      'archives': archives, 'run': str(root) if root else None,
                      'child_exit_observed': process is not None and process.poll() is not None,
                      'automatic_retraining': False}
            publish(stage / 'finished.json', result)
            print('STEP72_REMOTE_JOB_FINISHED ' + state, flush=True)
            return 0 if state == 'complete' else 1
    except BlockingIOError:
        return 0


def status(stage, offset=0):
    stage = stage_path(stage)
    require(type(offset) is int and offset >= 0, 'Log offset must be a nonnegative integer')
    if (stage / 'finished.json').exists():
        result = read_json(stage / 'finished.json')
    elif locked(stage / 'job.lock'):
        result = {'state': 'running' if (stage / 'started.json').exists() else 'starting', 'terminal': False}
    elif (stage / 'started.json').exists():
        result = {'state': 'interrupted', 'terminal': True, 'execution_complete': False, 'archives': [],
                  'error': {'type': 'SupervisorMissing', 'message': 'Started job has no live supervisor or final receipt; automatic retraining is refused'}}
    elif (stage / 'spawn.json').exists():
        requested = datetime.fromisoformat(read_json(stage / 'spawn.json')['requested_at'])
        age = (datetime.now(timezone.utc) - requested).total_seconds()
        if age <= STARTUP_SECONDS:
            result = {'state': 'starting', 'terminal': False}
        else:
            result = {'state': 'interrupted', 'terminal': True, 'execution_complete': False, 'archives': [],
                      'error': {'type': 'SupervisorStartupUncertain',
                                'message': 'Supervisor start was requested but no start receipt or live job lock appeared within 60 seconds; preserve this session'}}
    elif (stage / 'run/prepared.json').exists():
        result = {'state': 'prepared', 'terminal': False}
    else:
        result = {'state': 'preparing' if locked(stage / 'control.lock') else 'not_prepared', 'terminal': False}
    result = {**result, 'schema': SCHEMA, 'session_id': stage.name, 'stage': str(stage), 'observed_at': now()}
    log = ordinary_absolute(stage / 'remote-console.log')
    size = log.stat().st_size if log.exists() else 0
    require(offset <= size, 'Remote console log became shorter than the recorded offset')
    chunk = b''
    if size:
        with log.open('rb') as stream:
            stream.seek(offset)
            chunk = stream.read(LOG_CHUNK)
    result.update(log=chunk.decode('utf-8', errors='replace'), next_offset=offset + len(chunk),
                  log_bytes=size, more_log=(offset + len(chunk) < size))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('preflight')
    for name in ('prepare', 'start', 'status', 'supervise'):
        sub = commands.add_parser(name)
        sub.add_argument('--stage', required=True, type=Path)
        if name == 'prepare':
            sub.add_argument('--capture-sha', required=True)
        if name == 'status':
            sub.add_argument('--offset', type=int, default=0)
    args = parser.parse_args(argv)
    try:
        if args.command == 'supervise':
            return supervise(args.stage)
        if args.command == 'preflight':
            result = preflight()
        elif args.command == 'prepare':
            result = prepare(args.stage, args.capture_sha)
        elif args.command == 'start':
            result = start(args.stage)
        else:
            result = status(args.stage, args.offset)
        print(MARKER + json.dumps(result, sort_keys=True, allow_nan=False), flush=True)
        return 0
    except (Exception, KeyboardInterrupt) as error:
        print(MARKER + json.dumps({'schema': SCHEMA, 'state': 'error', 'ok': False,
                                  'error_type': type(error).__name__, 'error': str(error),
                                  'automatic_retraining': False}), flush=True)
        return 130 if isinstance(error, KeyboardInterrupt) else 1


if __name__ == '__main__':
    raise SystemExit(main())
