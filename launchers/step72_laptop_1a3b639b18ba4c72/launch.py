"""One laptop-owned Step72 job: native capture, remote learning, verified return."""
from __future__ import annotations

from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
import uuid
from zipfile import ZipFile

sys.dont_write_bytecode = True
from archive_run import create_archive, verify_archive

HOST = 'llm-60'
MARKER = 'STEP72_LAPTOP_JSON '
PACKAGE = 'Step72-Scientific-Stages.zip'
POLL_SECONDS = 10
RETRY_SECONDS = 20
GIB = 1024 ** 3
MIN_FREE_BYTES = 8 * GIB


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def ordinary(path):
    path = Path(os.path.abspath(Path(path).expanduser()))
    for parent in reversed((path, *path.parents)):
        require(not parent.is_symlink(), 'Symlink owned path refused: ' + str(parent))
    return path


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save_bytes(path, raw, *, replace=False):
    """Durable publication; permanent receipts are create-only."""
    path = ordinary(path)
    descriptor, temporary_name = tempfile.mkstemp(prefix='.step72-json-', dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            os.replace(temporary, path)
        else:
            os.link(temporary, path, follow_symlinks=False)
        folder = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(folder)
        finally:
            os.close(folder)
    finally:
        temporary.unlink(missing_ok=True)


def save_json(path, value, *, replace=False):
    save_bytes(path, (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode(),
               replace=replace)


def parse_record(output):
    rows = [line[len(MARKER):] for line in output.splitlines() if line.startswith(MARKER)]
    require(len(rows) == 1, 'Expected one remote status record; inspect launcher-console.log')
    return json.loads(rows[0])


class Console:
    def __init__(self, path):
        self.stream = ordinary(path).open('a', encoding='utf-8', buffering=1)

    def write(self, text):
        text = str(text)
        print(text, end='' if text.endswith('\n') else '\n', flush=True)
        self.stream.write(text + ('' if text.endswith('\n') else '\n'))
        self.stream.flush()

    def close(self):
        self.stream.close()


class Transport:
    """Reuse one authenticated SSH connection; keep all remote argv shell-quoted."""
    def __init__(self, console):
        self.console = console
        self.socket_directory = Path(tempfile.mkdtemp(prefix='dm72ssh-'))
        self.options = ['-o', 'ControlMaster=auto', '-o', 'ControlPersist=600',
                        '-o', 'ControlPath=' + str(self.socket_directory / 'socket'),
                        '-o', 'ConnectTimeout=15', '-o', 'ServerAliveInterval=15',
                        '-o', 'ServerAliveCountMax=3']
        self.stage = None

    def ssh(self, arguments):
        cmd = ['ssh', '-T', *self.options, HOST, shlex.join([str(a) for a in arguments])]
        result = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=None)
        if result.returncode:
            if result.stdout:
                self.console.write(result.stdout)
            if result.returncode == 255:
                raise ConnectionError('SSH connection failed (exit 255) on ' + HOST)
            try:
                record = parse_record(result.stdout)
            except (ValueError, RuntimeError):
                record = None
            reason = record.get('error') if isinstance(record, dict) else None
            raise RuntimeError('Remote command failed (exit ' + str(result.returncode) + '): '
                               + (str(reason) if reason else result.stdout[-4000:]))
        return result.stdout

    def python(self, code, *arguments):
        return parse_record(self.ssh(['python3', '-B', '-c', code, *map(str, arguments)]))

    def helper(self, action, *arguments):
        require(self.stage is not None, 'Remote session is not bound')
        return parse_record(self.ssh(['python3', '-B', str(self.stage / 'remote_job.py'),
                                     action, *map(str, arguments)]))

    def scp(self, source, destination):
        result = subprocess.run(['scp', *self.options, '--', str(source), str(destination)])
        if result.returncode:
            raise ConnectionError('SCP failed (exit ' + str(result.returncode) + '); partial transfer retained')

    def upload(self, source, target):
        source, target = Path(source), Path(target)
        expected = sha(source)
        check = self.python("""import hashlib,json,sys
from pathlib import Path
p=Path(sys.argv[1]); expected=sys.argv[2]
if p.is_symlink(): raise RuntimeError('Symlink transfer destination')
exists=p.exists()
if exists:
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 if h.hexdigest()!=expected:raise RuntimeError('Existing transferred file has different bytes: '+str(p))
print('STEP72_LAPTOP_JSON '+json.dumps({'already_verified':exists}))
""", target, expected)
        if check['already_verified']:
            return
        temporary = str(target) + '.upload-' + uuid.uuid4().hex
        self.console.write('STEP72_UPLOAD ' + source.name)
        self.scp(source, HOST + ':' + temporary)
        self.python("""import hashlib,json,os,sys
from pathlib import Path
p,d=Path(sys.argv[1]),Path(sys.argv[2]);expected=sys.argv[3]
if p.is_symlink() or d.is_symlink():raise RuntimeError('Symlink transfer path')
h=hashlib.sha256()
with p.open('rb') as f:
 for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
if h.hexdigest()!=expected:raise RuntimeError('Uploaded bytes differ')
os.link(p,d,follow_symlinks=False);p.unlink()
print('STEP72_LAPTOP_JSON '+json.dumps({'published':str(d),'sha256':expected}))
""", temporary, target, expected)


def session_for(app, state):
    path = state / 'session.json'
    binding = sha(app / 'SHA256SUMS.json')
    if path.exists():
        result = read_json(path)
        require(result['launcher_manifest_sha256'] == binding and result['host'] == HOST,
                'Saved session belongs to another launcher or host')
        return result
    session_id = 'step72_laptop_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_') + uuid.uuid4().hex[:8]
    project = ordinary(Path.home() / 'Projects/DanceMotion')
    result = {'schema': 'dancemotion.step72.laptop_session.v1', 'session_id': session_id,
              'created_utc': now(), 'host': HOST, 'laptop_hostname': platform.node(),
              'launcher_manifest_sha256': binding, 'package_sha256': sha(app / PACKAGE),
              'local_run': str(project / 'laptop-runs' / session_id),
              'return_directory': str(project / 'remote-runs'),
              'capture_location': 'laptop', 'learning_location': HOST,
              'automatic_retraining': False}
    save_json(path, result)
    return result


def bind_remote(app, state, session, transport):
    config_path = state / 'remote_session.json'
    if config_path.exists():
        result = read_json(config_path)
        require(result['session_id'] == session['session_id'], 'Remote session identity differs')
    else:
        remote = transport.python("""import json,platform,sys
from pathlib import Path
print('STEP72_LAPTOP_JSON '+json.dumps({'home':str(Path.home()),'hostname':platform.node(),'system':platform.system(),'python':sys.version}))
""")
        require(remote['system'] == 'Linux' and Path(remote['home']).is_absolute(),
                'Expected the existing Linux llm-60 account')
        stage = Path(remote['home']) / 'Projects/DanceMotion/remote-jobs' / session['session_id']
        result = {'session_id': session['session_id'], 'host': HOST, 'stage': str(stage),
                  'remote_home': remote['home'], 'remote_hostname': remote['hostname'],
                  'launcher_manifest_sha256': session['launcher_manifest_sha256']}
        save_json(config_path, result)
    transport.stage = Path(result['stage'])
    transport.python("""import json,os,sys
from pathlib import Path
p=Path(sys.argv[1]); expected=json.loads(sys.argv[2])
for a in (p,*p.parents):
 if a.is_symlink():raise RuntimeError('Symlink remote stage')
owner=p/'laptop_session.json'
if p.exists():
 if not owner.is_file() or json.loads(owner.read_text())!=expected:raise RuntimeError('Existing remote directory belongs to another session')
else:
 p.mkdir(parents=True,exist_ok=False)
 with owner.open('x') as f:
  json.dump(expected,f,sort_keys=True);f.write('\n');f.flush();os.fsync(f.fileno())
print('STEP72_LAPTOP_JSON '+json.dumps({'stage':str(p),'session_id':expected['session_id']}))
""", transport.stage, json.dumps(result, sort_keys=True))
    for name in ('remote_job.py', 'archive_run.py'):
        transport.upload(app / name, transport.stage / name)
    return result


def install_scientific(package, root):
    require(not root.exists() and not root.is_symlink(), 'Preserve existing local run: ' + str(root))
    # Reuse the scientific release's standard-library package validator.
    sys.path.insert(0, str(package))
    try:
        from dm72_io import validate_archive
        manifest = validate_archive(package)
    finally:
        sys.path.pop(0)
    root.parent.mkdir(parents=True, exist_ok=True)
    root.mkdir(exist_ok=False)
    with ZipFile(package) as source:
        for name in sorted(set(manifest) | {'SHA256SUMS.json'}):
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open(name) as incoming, target.open('xb') as outgoing:
                shutil.copyfileobj(incoming, outgoing, 1024 * 1024)
            if name in manifest:
                require(sha(target) == manifest[name], 'Scientific package changed during extraction')


def capture_local(app, state, session, preflight, console, lock_descriptor):
    root = ordinary(session['local_run'])
    ready = root / 'results/capture_ready.json'
    if ready.is_file():
        console.write('STEP72_REUSING_COMPLETED_LOCAL_CAPTURE ' + str(root))
        return root
    started = state / 'capture_started.json'
    if started.exists():
        raise RuntimeError('The saved capture started but has no completion receipt. It will not be repeated automatically. Preserved run: ' + str(root))
    binary = shutil.which('blender')
    require(binary is not None, 'Blender 5.0.1 must be available as blender on the laptop PATH')
    require(shutil.disk_usage(Path.home()).free >= MIN_FREE_BYTES,
            'At least 8 GiB free local space is required for capture, transfer, and returned archives')
    if not root.exists():
        install_scientific(app / PACKAGE, root)
    else:
        require(not (root / 'results').exists(), 'Unexpected existing local outputs; preserved: ' + str(root))
    save_json(started, {'started_utc': now(), 'pid': os.getpid(), 'run': str(root),
                        'blender': str(Path(binary).resolve()), 'host': platform.node()})
    console.write('STEP72_LOCAL_CAPTURE_START ' + str(root))
    arguments = [sys.executable, '-B', str(root / 'run.py'), '--stage', 'capture',
                 '--device', 'cuda:0', '--blender', str(Path(binary).resolve())]
    child = subprocess.Popen(arguments, cwd=root, stdin=subprocess.DEVNULL,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             bufsize=1, start_new_session=True, pass_fds=(lock_descriptor,),
                             env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1'))
    try:
        for line in child.stdout:
            console.write(line)
        returncode = child.wait()
    except KeyboardInterrupt:
        console.write('STEP72_STOPPING_LOCAL_CAPTURE Waiting for its owned Blender processes to stop and preserve evidence.')
        os.killpg(child.pid, signal.SIGINT)
        while True:
            try:
                for line in child.stdout:
                    console.write(line)
                child.wait()
                break
            except KeyboardInterrupt:
                console.write('STEP72_WAITING_FOR_LOCAL_CAPTURE_CLEANUP')
        raise
    finally:
        child.stdout.close()
    require(returncode == 0 and ready.is_file(),
            'Laptop capture did not complete (exit ' + str(returncode) + '); training has not started')
    console.write('STEP72_LOCAL_CAPTURE_READY images=480')
    return root


def prepare_input(app, state, session, remote, preflight, root, console):
    archive = state / 'capture_full.zip'
    transfer_path = state / 'transfer.json'
    if not archive.exists():
        console.write('STEP72_PACKAGING_VERIFIED_CAPTURE')
        receipt = create_archive(root, archive)
        save_json(state / 'capture_archive_receipt.json', receipt)
    checked = verify_archive(archive)
    require(checked['run_basename'] == session['session_id'], 'Capture archive belongs to another session')
    transfer = {'schema': 'dancemotion.step72.laptop_transfer.v1',
                'session_id': session['session_id'], 'run_basename': session['session_id'],
                'capture_sha256': checked['sha256'], 'capture_bytes': checked['archive_bytes'],
                'scientific_manifest_sha256': sha(root / 'SHA256SUMS.json'),
                'capture_ready_sha256': sha(root / 'results/capture_ready.json'),
                'launcher_manifest_sha256': session['launcher_manifest_sha256']}
    if transfer_path.exists():
        require(read_json(transfer_path) == transfer, 'Saved transfer binding differs')
    else:
        save_json(transfer_path, transfer)
    return archive, transfer


def archive_row(status):
    """The controller supplies a verified, terminal archive, never a log claim."""
    rows = status.get('archives', [])
    require(isinstance(rows, list) and len(rows) == 1, 'Remote terminal state must name exactly one verified full archive')
    row = rows[0]
    require(isinstance(row, dict) and isinstance(row.get('sha256'), str)
            and len(row['sha256']) == 64, 'Remote archive binding is incomplete')
    return row


def publish_return(source, destination, expected_sha, expected_bytes):
    receipt = verify_archive(source)
    require(receipt['sha256'] == expected_sha and receipt['archive_bytes'] == expected_bytes,
            'Returned archive differs from remote terminal receipt')
    with source.open('rb') as stream:
        os.fsync(stream.fileno())
    destination = ordinary(destination)
    if source != destination:
        require(not destination.exists(), 'Refusing to replace an existing returned archive')
        os.link(source, destination, follow_symlinks=False)
        source.unlink()
    folder = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(folder)
    finally:
        os.close(folder)
    receipt['archive'] = str(destination)
    return receipt


def collect_remote(state, session, remote, transport, status, console):
    row = archive_row(status)
    remote_archive = Path(row['path'])
    stage = Path(remote['stage'])
    require(remote_archive.is_absolute() and remote_archive.is_relative_to(stage)
            and remote_archive.name in (session['session_id'] + '_full.zip',
                                        session['session_id'] + '_failure_full.zip'),
            'Remote archive is outside this saved job')
    directory = ordinary(session['return_directory'])
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / remote_archive.name
    expected_bytes = row.get('archive_bytes', row.get('bytes'))
    require(type(expected_bytes) is int and expected_bytes > 0, 'Remote archive size is missing')
    if destination.exists():
        receipt = publish_return(destination, destination, row['sha256'], expected_bytes)
    else:
        require(shutil.disk_usage(directory).free >= expected_bytes + 128 * 1024 ** 2,
                'Insufficient local disk space for the returned ZIP; remote result is preserved')
        temporary = directory / ('.' + remote_archive.name + '.partial-' + uuid.uuid4().hex[:10])
        console.write('STEP72_RETURN_COPY ' + str(destination))
        transport.scp(HOST + ':' + str(remote_archive), temporary)
        receipt = publish_return(temporary, destination, row['sha256'], expected_bytes)
    require(receipt['run_basename'] == session['session_id'], 'Returned run identity differs')
    with ZipFile(destination) as z:
        report_name = session['session_id'] + '/results/run_report.json'
        completed = report_name in z.namelist() and json.loads(z.read(report_name)).get('execution_complete') is True
    require(status['state'] != 'complete' or completed,
            'Remote status claims completion without a complete scientific run report')
    sidecar = Path(str(destination) + '.sha256')
    line = receipt['sha256'] + '  ' + destination.name + '\n'
    if sidecar.exists():
        require(sidecar.read_text() == line, 'Existing local checksum sidecar differs')
    else:
        save_bytes(sidecar, line.encode('ascii'))
    result = {**receipt, 'archive_verification_status': receipt['status'],
              'status': 'COMPLETE' if completed and status['state'] == 'complete' else 'FAILED_WITH_FULL_ARCHIVE',
              'returned_utc': now(), 'session_id': session['session_id'],
              'remote_status': status['state']}
    save_json(state / 'returned.json', result)
    return result


def show_return(result, console):
    console.write('STEP72_LOCAL_RESULT ' + result['status'])
    console.write('STEP72_LOCAL_ZIP ' + result['archive'])
    console.write('STEP72_LOCAL_ZIP_BYTES ' + str(result['archive_bytes']))
    console.write('STEP72_LOCAL_ZIP_SHA256 ' + result['sha256'])
    console.write('STEP72_LOCAL_ZIP_VERIFIED all_payload_crc_and_sha256_checked=true')


def monitor(state, session, remote, transport, console):
    saved = state / 'monitor.json'
    offset = read_json(saved).get('offset', 0) if saved.exists() else 0
    previous = None
    while True:
        try:
            status = transport.helper('status', '--stage', remote['stage'], '--offset', offset)
            require(status.get('session_id', session['session_id']) == session['session_id'],
                    'Remote status belongs to another session')
            chunk = status.get('log', '')
            if chunk:
                console.write(chunk)
            offset = status.get('next_offset', offset)
            save_json(saved, {'offset': offset, 'observed_utc': now(), 'status': status}, replace=True)
            current = status['state']
            if current != previous:
                console.write('STEP72_REMOTE_STATE ' + current)
                previous = current
            if current in ('complete', 'failed'):
                if status.get('more_log'):
                    continue
                try:
                    return collect_remote(state, session, remote, transport, status, console)
                except ConnectionError as error:
                    console.write('STEP72_RETURN_PENDING ' + str(error) + '; retrying this same result in 20 seconds.')
                    time.sleep(RETRY_SECONDS)
                    continue
            if current in ('interrupted', 'unknown', 'failed_no_archive', 'not_prepared'):
                raise RuntimeError('The saved remote job is interrupted or uncertain. It has been preserved and will not be trained again automatically: ' + remote['stage'])
            if current == 'prepared':
                # A lost start acknowledgment is safe: the server's permanent
                # start receipt and exclusive job lock make start idempotent.
                transport.helper('start', '--stage', remote['stage'])
            time.sleep(POLL_SECONDS)
        except ConnectionError as error:
            console.write('STEP72_RECONNECTING ' + str(error) + '; checking the same job again in 20 seconds.')
            time.sleep(RETRY_SECONDS)


def copy_local_failure(state, session, console):
    root = Path(session['local_run'])
    source = root.parent / (root.name + '_failure_full.zip')
    if not source.is_file():
        return None
    receipt = verify_archive(source)
    directory = ordinary(session['return_directory'])
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / source.name
    if not destination.exists():
        temporary = directory / ('.' + source.name + '.partial-' + uuid.uuid4().hex[:10])
        with source.open('rb') as incoming, temporary.open('xb') as outgoing:
            shutil.copyfileobj(incoming, outgoing, 1024 * 1024)
        checked = publish_return(temporary, destination, receipt['sha256'], receipt['archive_bytes'])
    else:
        checked = publish_return(destination, destination, receipt['sha256'], receipt['archive_bytes'])
    result = {**checked, 'archive_verification_status': checked['status'],
              'status': 'LOCAL_CAPTURE_FAILED_WITH_FULL_ARCHIVE', 'returned_utc': now(),
              'session_id': session['session_id'], 'gpu_training_started': False}
    if not (state / 'returned.json').exists():
        save_json(state / 'returned.json', result)
    show_return(result, console)
    return result


def execute(app, state, console, lock_descriptor):
    session = session_for(app, state)
    if (state / 'returned.json').exists():
        result = read_json(state / 'returned.json')
        checked = verify_archive(Path(result['archive']))
        require(checked['sha256'] == result['sha256'], 'Previously returned ZIP changed')
        show_return(result, console)
        return 0 if result['status'] == 'COMPLETE' else 1
    require(shutil.which('ssh') and shutil.which('scp'), 'OpenSSH ssh and scp must be installed on the laptop')
    console.write('STEP72_SAVED_SESSION ' + session['session_id'])
    console.write('STEP72_WORK_SPLIT laptop=Blender_capture_and_native_verification llm-60=training_and_evaluation')
    transport = Transport(console)
    if (state / 'remote_start_requested.json').exists():
        remote = read_json(state / 'remote_session.json')
        require(remote['session_id'] == session['session_id'], 'Saved remote session identity differs')
        transport.stage = Path(remote['stage'])
        result = monitor(state, session, remote, transport, console)
        show_return(result, console)
        return 0 if result['status'] == 'COMPLETE' else 1
    remote = bind_remote(app, state, session, transport)
    console.write('STEP72_REMOTE_PREFLIGHT Checking existing Python, CUDA, and disk space before laptop capture.')
    preflight = transport.helper('preflight')
    require(preflight.get('ok', preflight.get('status') == 'REMOTE_PREFLIGHT_OK'),
            'Remote learning environment preflight did not pass: ' + json.dumps(preflight))
    save_json(state / ('preflight_' + uuid.uuid4().hex[:8] + '.json'), preflight)
    root = capture_local(app, state, session, preflight, console, lock_descriptor)
    archive, transfer = prepare_input(app, state, session, remote, preflight, root, console)
    transport.upload(archive, transport.stage / 'capture_full.zip')
    transport.upload(state / 'transfer.json', transport.stage / 'transfer.json')
    console.write('STEP72_REMOTE_PREPARE Verifying and extracting the complete capture on llm-60.')
    prepared = transport.helper('prepare', '--stage', remote['stage'], '--capture-sha', transfer['capture_sha256'])
    save_json(state / 'remote_prepared.json', prepared, replace=True)
    save_json(state / 'remote_start_requested.json', {'requested_utc': now(), 'session_id': session['session_id'],
                                                   'remote_stage': remote['stage']})
    try:
        started = transport.helper('start', '--stage', remote['stage'])
        console.write('STEP72_REMOTE_START ' + json.dumps(started, sort_keys=True))
    except ConnectionError:
        console.write('STEP72_START_ACK_PENDING Reconnecting to the same saved job; no replacement run will be created.')
    result = monitor(state, session, remote, transport, console)
    show_return(result, console)
    return 0 if result['status'] == 'COMPLETE' else 1


def main():
    app = Path(__file__).resolve().parent
    state = ordinary(app / 'state')
    state.mkdir(exist_ok=True)
    with ordinary(state / 'launcher.lock').open('a+b') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('STEP72_LAPTOP_ALREADY_RUNNING This saved job already has a local owner. Keep its terminal open; no second capture or training was started.', flush=True)
            return 2
        console = Console(state / 'launcher-console.log')
        try:
            return execute(app, state, console, lock.fileno())
        except (Exception, KeyboardInterrupt) as error:
            save_json(state / ('error_' + uuid.uuid4().hex[:10] + '.json'),
                      {'observed_utc': now(), 'error_type': type(error).__name__, 'error': str(error),
                       'traceback': traceback.format_exc(), 'automatic_retraining': False})
            console.write('STEP72_LAPTOP_STOP ' + (str(error) or type(error).__name__))
            session = read_json(state / 'session.json') if (state / 'session.json').exists() else None
            if session:
                try:
                    copy_local_failure(state, session, console)
                except Exception as secondary:
                    console.write('STEP72_LOCAL_FAILURE_COPY_ERROR ' + str(secondary))
            console.write('STEP72_LAUNCHER_STATE ' + str(state))
            console.write('Run the SAME downloaded ZIP again to reconnect or retrieve this saved job.')
            return 130 if isinstance(error, KeyboardInterrupt) else 1
        finally:
            console.close()


if __name__ == '__main__':
    raise SystemExit(main())
