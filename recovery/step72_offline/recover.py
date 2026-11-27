"""Copy the working portable Blender runtime, run unchanged Step72, retain returns.

Run on codiserver with Python's standard library. No downloads, installation,
automatic retry, source cleanup, or scientific changes are performed.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import shlex
import shutil
import stat
import subprocess
import sys
import tarfile
import traceback
import zipfile

sys.dont_write_bytecode = True
HOST = 'llm-60'
PACKAGE_NAME = 'DanceMotion-Step72-Coverage-Comparison-r2.zip'
PACKAGE_SHA256 = '7336ea5aaabd89ed76cf103687454cfab3cb6cea987558555176321574ae5d68'
RUN_NAME = 'step72_runtime_retry'
STAGE_NAME = 'step72_offline'
MARKER = 'STEP72_RECOVERY_JSON '
DISCOVERY = """import bpy,json,platform,sys
print('STEP72_RECOVERY_JSON '+json.dumps({
 'version':list(bpy.app.version),'version_string':bpy.app.version_string,
 'build_hash':bpy.app.build_hash.decode(),'binary_path':bpy.app.binary_path,
 'system_resource_path':bpy.utils.resource_path('SYSTEM'),
 'local_resource_path':bpy.utils.resource_path('LOCAL'),
 'bpy_module_path':bpy.__file__,'python_prefix':sys.prefix,
 'system':platform.system(),'machine':platform.machine()}))
"""


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def parse_marker(output):
    values = [line[len(MARKER):] for line in output.splitlines() if line.startswith(MARKER)]
    require(len(values) == 1, 'Expected exactly one native/remote discovery record')
    return json.loads(values[0])


def command(arguments, *, capture=False, check=True):
    print('STEP72_RECOVERY_EXECUTE ' + shlex.join([str(x) for x in arguments]), flush=True)
    return subprocess.run([str(x) for x in arguments], check=check, text=True,
                          stdout=subprocess.PIPE if capture else None)


def remote_python(code, *arguments, capture=True):
    return command(['ssh', '-T', HOST, shlex.join(['python3', '-c', code, *map(str, arguments)])],
                   capture=capture)


def native_info(binary, log):
    arguments = [str(binary), '--factory-startup', '--disable-autoexec', '-b',
                 '--python-exit-code', '1', '--python-expr', DISCOVERY]
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    with Path(log).open('x', encoding='utf-8') as stream:
        result = subprocess.run(arguments, stdout=stream, stderr=subprocess.STDOUT,
                                text=True, env=environment, timeout=90)
    require(result.returncode == 0, 'Native Blender discovery failed; inspect ' + str(log))
    info = parse_marker(Path(log).read_text(errors='replace'))
    require(info['version'] == [5, 0, 1] and info['version_string'] == '5.0.1',
            'Required Blender5.0.1; discovered ' + json.dumps(info))
    require(info['system'] == 'Linux' and info['machine'].lower() in ('x86_64', 'amd64'),
            'This recovery requires a Linux x64 Blender runtime: ' + json.dumps(info))
    return info


def portable_root(info):
    binary = Path(info['binary_path']).resolve(strict=True)
    root = binary.parent
    resource = Path(info['local_resource_path']).resolve(strict=True)
    bpy_module = Path(info['bpy_module_path']).resolve(strict=True)
    python_prefix = Path(info['python_prefix']).resolve(strict=True)
    broad = {Path(x) for x in ('/', '/usr', '/usr/bin', '/usr/local', '/usr/local/bin',
                               '/bin', '/sbin', '/opt', '/app', '/snap')}
    broad.update((Path.home(), Path.home() / '.local', Path.home() / '.local/bin'))
    require(root not in broad and binary.name == 'blender',
            'Not a dedicated portable Blender directory: ' + json.dumps(info))
    require(binary.is_file() and os.access(binary, os.X_OK), 'Native Blender is not executable: ' + str(binary))
    require((root / '5.0').is_dir() and (root / 'lib').is_dir()
            and resource == (root / '5.0').resolve(strict=True),
            'The actual installation is not a complete contained portable tree: ' + json.dumps(info))
    require(resource.is_relative_to(root), 'Blender resources escape its installation: ' + str(resource))
    require(bpy_module.is_file() and bpy_module.is_relative_to(resource)
            and python_prefix.is_dir() and python_prefix.is_relative_to(resource),
            'Loaded Blender/Python resources are outside the portable runtime: ' + json.dumps(info))
    return root


def tree_manifest(root):
    """Inventory without following directory links; byte hashes describe the copy."""
    root = Path(root).resolve(strict=True)
    rows = {}
    pending = [root]
    while pending:
        path = pending.pop()
        name = 'blender' + (('/' + path.relative_to(root).as_posix()) if path != root else '')
        before = path.lstat()
        mode = stat.S_IMODE(before.st_mode) & 0o777
        metadata = {'mode': mode, 'mtime_ns': before.st_mtime_ns}
        if stat.S_ISLNK(before.st_mode):
            target = os.readlink(path)
            require(not os.path.isabs(target) and path.resolve(strict=True).is_relative_to(root),
                    'Nonportable runtime link: ' + str(path) + ' -> ' + target)
            rows[name] = {'kind': 'symlink', **metadata, 'target': target}
        elif stat.S_ISDIR(before.st_mode):
            rows[name] = {'kind': 'directory', **metadata}
            pending.extend(sorted(path.iterdir(), reverse=True))
        elif stat.S_ISREG(before.st_mode):
            digest = sha(path)
            after = path.lstat()
            require((before.st_ino, before.st_size, before.st_mtime_ns, before.st_mode)
                    == (after.st_ino, after.st_size, after.st_mtime_ns, after.st_mode),
                    'Runtime file changed during inventory: ' + str(path))
            rows[name] = {'kind': 'file', **metadata, 'bytes': before.st_size, 'sha256': digest}
        else:
            raise RuntimeError('Special runtime file refused: ' + str(path))
    return dict(sorted(rows.items()))


def make_runtime_archive(root, path, manifest):
    with Path(path).open('xb') as destination, tarfile.open(fileobj=destination, mode='w:gz', compresslevel=1) as archive:
        for name, row in manifest.items():
            source = root.joinpath(*PurePosixPath(name).parts[1:])
            member = tarfile.TarInfo(name)
            member.mode = row['mode']
            seconds, nanoseconds = divmod(row['mtime_ns'], 1000000000)
            member.mtime = seconds
            member.pax_headers['mtime'] = str(seconds) + '.' + str(nanoseconds).zfill(9)
            if row['kind'] == 'directory':
                member.type = tarfile.DIRTYPE
                archive.addfile(member)
            elif row['kind'] == 'symlink':
                member.type = tarfile.SYMTYPE
                member.linkname = row['target']
                archive.addfile(member)
            else:
                member.size = row['bytes']
                with source.open('rb') as stream:
                    archive.addfile(member, stream)
    require(tree_manifest(root) == manifest, 'Local runtime changed while being copied; retained artifacts are not approved')


def extract_runtime(archive_path, stage, manifest):
    """Only create manifest-declared files, directories and links in a fresh tree."""
    require(not (stage / 'blender').exists() and not (stage / 'blender').is_symlink(),
            'Keep the existing copied runtime; no extraction overwrite')
    with tarfile.open(archive_path, 'r:gz') as archive:
        members = archive.getmembers()
        require(len(members) == len(manifest) and {m.name for m in members} == set(manifest),
                'Runtime archive inventory differs from the source manifest')
        for member in members:
            parts = PurePosixPath(member.name).parts
            require(parts and parts[0] == 'blender' and not member.name.startswith('/')
                    and all(x not in ('', '.', '..') for x in member.name.split('/'))
                    and '\\' not in member.name, 'Unsafe runtime member: ' + member.name)
            row = manifest[member.name]
            require((member.mode & 0o777) == row['mode'], 'Runtime member mode differs')
            for parent in PurePosixPath(member.name).parents:
                if str(parent) != '.':
                    require(manifest.get(str(parent), {}).get('kind') == 'directory', 'Linked or missing runtime parent')
            require((row['kind'] == 'directory' and member.isdir())
                    or (row['kind'] == 'file' and member.isfile() and member.size == row['bytes'])
                    or (row['kind'] == 'symlink' and member.issym() and member.linkname == row['target']
                        and not os.path.isabs(member.linkname)), 'Runtime member type/content differs')
        for member in sorted(members, key=lambda m: (len(PurePosixPath(m.name).parts), m.name)):
            if member.isdir():
                (stage / member.name).mkdir(mode=0o700, exist_ok=False)
        for member in members:
            path = stage / member.name
            if member.isfile():
                with archive.extractfile(member) as source, path.open('xb') as destination:
                    shutil.copyfileobj(source, destination, 1024 * 1024)
                require(sha(path) == manifest[member.name]['sha256'], 'Copied runtime bytes differ: ' + member.name)
                path.chmod(member.mode & 0o777)
                os.utime(path, ns=(manifest[member.name]['mtime_ns'],) * 2)
        for member in members:
            if member.issym():
                os.symlink(member.linkname, stage / member.name)
                os.utime(stage / member.name, ns=(manifest[member.name]['mtime_ns'],) * 2, follow_symlinks=False)
        for member in sorted(members, key=lambda m: len(PurePosixPath(m.name).parts), reverse=True):
            if member.isdir():
                (stage / member.name).chmod(member.mode & 0o777)
                os.utime(stage / member.name, ns=(manifest[member.name]['mtime_ns'],) * 2)
    require(tree_manifest(stage / 'blender') == manifest, 'Extracted runtime differs from source manifest')


def remote_prepare(stage, transfer_sha):
    require(sha(stage / 'transfer.json') == transfer_sha, 'Transfer description binding differs')
    transfer = read_json(stage / 'transfer.json')
    for name, expected in transfer['files_sha256'].items():
        require(Path(name).name == name and sha(stage / name) == expected, 'Transferred file differs: ' + name)
    require(sha(stage / PACKAGE_NAME) == PACKAGE_SHA256, 'Wrong Step72 experiment package')
    manifest = read_json(stage / 'runtime_manifest.json')
    extract_runtime(stage / 'blender_runtime.tar.gz', stage, manifest)
    info = native_info(stage / 'blender/blender', stage / 'remote_native.log')
    require(portable_root(info) == stage / 'blender', 'Remote Blender selected resources outside the copied runtime')
    require(info['build_hash'] == transfer['source_native']['build_hash'], 'Native Blender build changed during transfer')
    require(tree_manifest(stage / 'blender') == manifest, 'Native discovery changed copied runtime bytes')
    write_json(stage / 'remote_preparation.json', {
        'status': 'COPIED_RUNTIME_AND_NATIVE_STARTUP_VERIFIED', 'native': info,
        'manifest_sha256': sha(stage / 'runtime_manifest.json'),
        'package_sha256': PACKAGE_SHA256, 'graphics_probe_executed': False,
        'scientific_capture_or_training_executed': False,
        'scope': 'Transferred runtime byte/link inventory and direct native startup only.'})


def copy_from_remote(remote, destination):
    require(not destination.exists() and not destination.is_symlink(), 'Refusing to overwrite return: ' + str(destination))
    command(['scp', '--', HOST + ':' + str(remote), str(destination)])


def manual_commands(remote_stage, remote_run, local_return):
    package = remote_stage / PACKAGE_NAME
    manual_return = local_return / 'manual_return'
    print('STEP72_RECOVERY_MANUAL_ARCHIVE_AFTER_CHILDREN_STOP ' + shlex.join([
        'ssh', '-t', HOST, shlex.join(['python3', '-B', str(package), 'archive', '--run', str(remote_run),
                                     '--archive', str(remote_run.parent / (RUN_NAME + '_manual_full.zip'))])]), flush=True)
    script = '''mkdir -p -- "$1"
mkdir -m 700 -- "$2"
scp -- "$3" "$2/"
cd -- "$2"
for archive in *_full.zip; do
  test -f "$archive"
  if [ -f "$archive.sha256" ]; then sha256sum --check -- "$archive.sha256"; fi
  python3 -B "$4" verify "$PWD/$archive"
done'''
    print('STEP72_RECOVERY_MANUAL_COPY_AND_VERIFY ' + shlex.join([
        'bash', '-e', '-c', script, 'step72-manual-return', str(local_return), str(manual_return),
        HOST + ':' + str(remote_run.parent / (RUN_NAME + '*_full.zip*')),
        str(Path(__file__).resolve().parent / PACKAGE_NAME)]), flush=True)


def collect_preparation(remote_stage, state):
    names = ['remote_preparation.json', 'remote_preparation_failure.json', 'remote_native.log']
    query = "import json,pathlib,sys; p=pathlib.Path(sys.argv[1]); names=json.loads(sys.argv[2]); print('STEP72_RECOVERY_JSON '+json.dumps([n for n in names if (p/n).is_file() and not (p/n).is_symlink()]))"
    found = parse_marker(remote_python(query, remote_stage, json.dumps(names)).stdout)
    require(isinstance(found, list) and all(n in names for n in found), 'Invalid remote preparation inventory')
    for name in found:
        copy_from_remote(remote_stage / name, state / name)


def collect_return(remote_stage, remote_run, local_return, package):
    local_return.mkdir(parents=True, exist_ok=False)
    names = [RUN_NAME + suffix for suffix in ('_full.zip', '_full.zip.sha256',
                                             '_failure_full.zip', '_failure_full.zip.sha256')]
    query = "import json,pathlib,sys; p=pathlib.Path(sys.argv[1]); names=json.loads(sys.argv[2]); print('STEP72_RECOVERY_JSON '+json.dumps([n for n in names if (p/n).is_file() and not (p/n).is_symlink()]))"
    found = parse_marker(remote_python(query, remote_run.parent, json.dumps(names)).stdout)
    require(isinstance(found, list) and all(n in names for n in found), 'Invalid remote archive inventory')
    for name in found:
        copy_from_remote(remote_run.parent / name, local_return / name)
    archives = [name for name in found if name.endswith('.zip')]
    require(archives, 'No completed run archive was available; preserve the remote run and use the printed manual commands')
    verified = []
    for name in archives:
        path = local_return / name
        sidecar = path.with_name(path.name + '.sha256')
        require(sidecar.is_file(), 'Archive retained but its remote SHA256 sidecar is missing: ' + name)
        require(sidecar.read_text().strip() == sha(path) + '  ' + name, 'Transferred archive SHA256 differs: ' + name)
        result = command([sys.executable, '-B', str(package), 'verify', str(path)], capture=True)
        receipt = json.loads(result.stdout)
        require(receipt['sha256'] == sha(path) and receipt['all_payload_crc_and_sha256_checked'],
                'Internal full-run archive verification did not pass')
        verified.append(receipt)
        print('STEP72_RECOVERY_VERIFIED_RETURN ' + str(path), flush=True)
    write_json(local_return / 'return_verification.json', {'status': 'FULL_RETURN_ARCHIVES_VERIFIED', 'archives': verified})
    return verified


def local_main():
    bundle = Path(__file__).resolve().parent
    package = bundle / PACKAGE_NAME
    require(package.is_file() and not package.is_symlink() and sha(package) == PACKAGE_SHA256,
            'The exact corrected Step72 ZIP must remain beside recover.py: ' + str(package))
    state = bundle / 'state'
    state.mkdir(exist_ok=False)
    remote_stage = remote_run = local_return = None
    run_started = False
    preparation_attempted = False
    verified_returns = None
    error = None
    exit_code = 1
    try:
        executable = shutil.which('blender')
        require(executable is not None, 'No local blender command found on codiserver')
        info = native_info(executable, state / 'local_native.log')
        write_json(state / 'source_native.json', info)
        print('STEP72_RECOVERY_LOCAL_NATIVE ' + json.dumps(info, sort_keys=True), flush=True)
        runtime = portable_root(info)
        direct = native_info(runtime / 'blender', state / 'local_direct_native.log')
        require(direct['build_hash'] == info['build_hash'] and portable_root(direct) == runtime,
                'The actual binary cannot reproduce the launcher runtime directly')
        manifest = tree_manifest(runtime)
        write_json(state / 'runtime_manifest.json', manifest)
        print('STEP72_RECOVERY_PACK_RUNTIME files=' + str(len(manifest)) + ' root=' + str(runtime), flush=True)
        make_runtime_archive(runtime, state / 'blender_runtime.tar.gz', manifest)
        profile_code = "import json,pathlib,platform; print('STEP72_RECOVERY_JSON '+json.dumps({'user_root':str(pathlib.Path.home()),'system':platform.system(),'machine':platform.machine()}))"
        profile = parse_marker(remote_python(profile_code).stdout)
        require(profile['system'] == 'Linux' and profile['machine'].lower() in ('x86_64', 'amd64'), 'Remote host is not Linux x64')
        remote_user = PurePosixPath(profile['user_root'])
        require(remote_user.is_absolute() and '..' not in remote_user.parts, 'Invalid remote user directory')
        remote_project = remote_user / 'Projects/DanceMotion'
        remote_stage = remote_project / 'runtime-recovery' / STAGE_NAME
        remote_run = remote_project / 'runs' / RUN_NAME
        local_return = Path.home() / 'Projects/DanceMotion/remote-runs' / RUN_NAME
        require(not local_return.exists() and not local_return.is_symlink(), 'Return directory already exists; preserve it: ' + str(local_return))
        create_code = """import pathlib,sys
stage=pathlib.Path(sys.argv[1]); run=pathlib.Path(sys.argv[2])
paths=[stage,run]+[run.parent/(run.name+s) for s in ('_full.zip','_full.zip.sha256','_failure_full.zip','_failure_full.zip.sha256')]
for p in paths:
 if p.exists() or p.is_symlink(): raise RuntimeError('Existing recovery/run path preserved: '+str(p))
for p in (*stage.parents,*run.parents):
 if p.is_symlink(): raise RuntimeError('Symlink destination ancestor refused: '+str(p))
stage.mkdir(parents=True,exist_ok=False)
"""
        transfer_files = {'recover.py': Path(__file__).resolve(), PACKAGE_NAME: package,
                          'runtime_manifest.json': state / 'runtime_manifest.json',
                          'blender_runtime.tar.gz': state / 'blender_runtime.tar.gz'}
        transfer = {'schema': 'dancemotion.step72.offline_transfer.v1', 'source_native': info,
                    'source_runtime': str(runtime), 'remote_stage': str(remote_stage), 'remote_run': str(remote_run),
                    'files_sha256': {name: sha(path) for name, path in transfer_files.items()},
                    'network_downloads': False, 'scientific_package_changed': False}
        require(transfer['files_sha256'][PACKAGE_NAME] == PACKAGE_SHA256, 'Experiment ZIP changed during preparation')
        write_json(state / 'transfer.json', transfer)
        remote_python(create_code, remote_stage, remote_run, capture=False)
        for name, path in {**transfer_files, 'transfer.json': state / 'transfer.json'}.items():
            command(['scp', '--', str(path), HOST + ':' + str(remote_stage / name)])
        preparation_attempted = True
        command(['ssh', '-T', HOST, shlex.join(['python3', '-B', str(remote_stage / 'recover.py'),
                                              '--remote-prepare', sha(state / 'transfer.json')])])
        learning_python = remote_user / 'Projects/character-workshop/ComfyUI/.venv/bin/python'
        invocation = [str(learning_python), '-B', str(remote_stage / PACKAGE_NAME), 'run',
                      '--output', str(remote_run), '--device', 'cuda:0', '--blender', str(remote_stage / 'blender/blender')]
        write_json(state / 'launch.json', {'remote_command': invocation, 'local_return': str(local_return),
                                          'recovery_receipts_are_separate_from_scientific_archive': True})
        run_started = True
        exit_code = command(['ssh', '-t', HOST, shlex.join(invocation)], check=False).returncode
    except (Exception, KeyboardInterrupt) as exc:
        error = {'type': type(exc).__name__, 'message': str(exc), 'traceback': traceback.format_exc()}
        print('STEP72_RECOVERY_STOP ' + str(exc), file=sys.stderr, flush=True)
    finally:
        if preparation_attempted:
            try:
                collect_preparation(remote_stage, state)
            except (Exception, KeyboardInterrupt) as exc:
                write_json(state / 'preparation_copy_failure.json', {
                    'type': type(exc).__name__, 'message': str(exc), 'remote_stage': str(remote_stage)})
                if error is None:
                    error = {'type': type(exc).__name__, 'message': str(exc),
                             'stage': 'preparation_receipt_copy', 'traceback': traceback.format_exc()}
                print('STEP72_RECOVERY_PREPARATION_RECEIPTS_INCOMPLETE ' + str(exc), file=sys.stderr, flush=True)
        if run_started:
            try:
                verified_returns = collect_return(remote_stage, remote_run, local_return, package)
            except (Exception, KeyboardInterrupt) as exc:
                secondary = {'type': type(exc).__name__, 'message': str(exc),
                             'stage': 'scientific_return_copy', 'traceback': traceback.format_exc()}
                write_json(state / 'return_copy_failure.json', secondary)
                if error is None:
                    error = secondary
                print('STEP72_RECOVERY_RETURN_INCOMPLETE ' + str(exc), file=sys.stderr, flush=True)
        if run_started and not verified_returns:
            manual_commands(remote_stage, remote_run, local_return)
        write_json(state / 'recovery_result.json', {
            'schema': 'dancemotion.step72.offline_recovery.v1', 'experiment_exit_code': exit_code,
            'experiment_launch_attempted': run_started, 'error': error,
            'verified_return_archives': verified_returns,
            'local_return': str(local_return) if local_return else None,
            'state': str(state), 'failed_run_and_download_cache_preserved': True,
            'runtime_transfer_is_not_graphics_or_learning_validation': True})
        evidence = (local_return if local_return and local_return.is_dir() else state) / 'step72_recovery_evidence.zip'
        with zipfile.ZipFile(evidence, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(state.iterdir()):
                if path.is_file() and path.name != 'blender_runtime.tar.gz' and path != evidence:
                    archive.write(path, 'local/' + path.name)
            if local_return and local_return.is_dir():
                for name in ('remote_preparation.json', 'remote_native.log', 'return_verification.json'):
                    path = local_return / name
                    if path.is_file(): archive.write(path, 'remote/' + name)
        print('STEP72_RECOVERY_EVIDENCE ' + str(evidence), flush=True)
    return 0 if error is None and exit_code == 0 else 1


if __name__ == '__main__':
    try:
        if len(sys.argv) == 3 and sys.argv[1] == '--remote-prepare':
            stage = Path(__file__).resolve().parent
            try:
                remote_prepare(stage, sys.argv[2])
            except BaseException as exc:
                write_json(stage / 'remote_preparation_failure.json', {
                    'type': type(exc).__name__, 'message': str(exc), 'traceback': traceback.format_exc(),
                    'partial_outputs_preserved': True})
                raise
        else:
            require(len(sys.argv) == 1, 'Run recover.py without arguments on codiserver')
            raise SystemExit(local_main())
    except (Exception, KeyboardInterrupt) as exc:
        print('STEP72_RECOVERY_STOP ' + str(exc), file=sys.stderr, flush=True)
        raise SystemExit(1)
