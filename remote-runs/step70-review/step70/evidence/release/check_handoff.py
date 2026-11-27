#!/usr/bin/env python3
"""Step70 handoff checks with explicit non-learning fixtures and owned children."""
from __future__ import annotations

import ast
import importlib.util
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import warnings
from zipfile import ZIP_STORED, ZipFile, ZipInfo

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / 'work/step70_package'
OUTPUT = Path(__file__).resolve().parent
CPU_PYTHON = ROOT / 'work/step70_cpu_env/bin/python'
sys.path.insert(0, str(PACKAGE))
import archive_run
import bundle_io as io


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


installer = load('step70_installer_under_test', PACKAGE / '__main__.py')
driver = load('step70_driver_under_test', PACKAGE / 'run.py')
ATTEMPT = Path(tempfile.mkdtemp(prefix='attempt-', dir=OUTPUT))
CHECKS = []


def check(name, function):
    detail = function()
    CHECKS.append({'name': name, 'status': 'passed', 'detail': detail})
    print('PASS ' + name, flush=True)


def reject(function):
    try:
        function()
    except Exception as error:
        return type(error).__name__
    raise AssertionError('Expected rejection')


def fixture_files():
    files = {name: (PACKAGE / name).read_bytes()
             for name in ('__main__.py', 'run.py', 'bundle_io.py', 'archive_run.py')}
    files.update({name: b'{}\n' for name in io.REQUIRED - set(files)})
    files['reference/input/images/example.png'] = b'EXPLICIT NON-IMAGE HANDOFF FIXTURE\n'
    files['reference/results/final.pt'] = b'EXPLICIT NON-MODEL ORIGINAL CHECKPOINT FIXTURE\n'
    files['dm70_worker.py'] = b'''import argparse,json
from pathlib import Path
p=argparse.ArgumentParser()
for n in ('runroot','branch','device'): p.add_argument('--'+n,required=True)
a=p.parse_args(); root=Path(a.runroot); out=root/'results'/a.branch
out.mkdir(exist_ok=False)
(out/'start_predictions.json').write_text('{}')
(out/'curve.jsonl').write_text('{"fixture":true}\\n')
(out/'final.pt').write_bytes(b'EXPLICIT NON-MODEL BRANCH CHECKPOINT FIXTURE')
(out/'predictions.json').write_text('{}')
(out/'report.json').write_text(json.dumps({'status':'STEP70_BRANCH_COMPLETE','branch':a.branch,'fixture':True}))
print('EXPLICIT_HANDOFF_FIXTURE_NO_LEARNING '+a.branch)
'''
    files['dm70_verify.py'] = b'''import argparse,json
from pathlib import Path
p=argparse.ArgumentParser()
for n in ('runroot','device'): p.add_argument('--'+n,required=True)
a=p.parse_args()
v={'status':'STEP70_PAIRED_CHECKPOINTS_VERIFIED','common_start_verified':True,'strict_runtime_match':True,'branches':{b:{'fit_goal_met':False} for b in ('control','lower_lr')},'fixture':True}
(Path(a.runroot)/'results/verification.json').write_text(json.dumps(v))
print('EXPLICIT_HANDOFF_FIXTURE_NO_CHECKPOINT_INFERENCE')
'''
    files['dm70_review.py'] = b'''def write_review(root, report):
 (root/'results/index.html').write_text('<!doctype html><p>Explicit handoff fixture; no learning.</p>')
'''
    return files


def sealed(files):
    return {**files, 'SHA256SUMS.json': io.encoded({name: io.digest(raw) for name, raw in sorted(files.items())})}


def write_zip(path, payload, extra=None):
    with ZipFile(path, 'w', compression=ZIP_STORED) as archive:
        for name, raw in payload.items():
            archive.writestr(name, raw)
        if extra is not None:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', UserWarning)
                archive.writestr(*extra)


def install_fixture(name, files=None):
    root = ATTEMPT / name
    root.mkdir()
    for name, raw in sealed(files or fixture_files()).items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return root


def harness(root, *, blocked=False, packaging_failure=False):
    code = '''import sys
sys.dont_write_bytecode=True
sys.path.insert(0,sys.argv[1])
import run
run.probe_environment=lambda d: {'schema':'explicit.test.environment','requested_device':d,'python':{'version':'fixture','executable':sys.executable},'packages':{},'device':None,'blocked_reasons':REASONS,'ready':READY,'status':STATUS,'fixture':True}
PATCH
raise SystemExit(run.run('cpu'))
'''.replace('REASONS', "['CONTROLLED_DEPENDENCY_ABSENCE']" if blocked else '[]')
    code = code.replace('READY', str(not blocked)).replace('STATUS', repr('STEP70_ENVIRONMENT_BLOCKED' if blocked else 'STEP70_ENVIRONMENT_READY'))
    code = code.replace('PATCH', "def fail_archive(*a,**k): raise OSError('CONTROLLED_PACKAGING_FAILURE')\nrun.create_archive=fail_archive" if packaging_failure else '')
    result = subprocess.run([sys.executable, '-B', '-c', code, str(root)], capture_output=True, text=True, timeout=30)
    (ATTEMPT / (root.name + '_console.txt')).write_text(result.stdout + result.stderr)
    return result


def assert_complete_archive(root, suffix='_full.zip'):
    archive_path = root.parent / (root.name + suffix)
    verified = archive_run.verify_archive(archive_path)
    local = io.files_under(root)
    with ZipFile(archive_path) as archive:
        manifest = io.strict_json(archive.read('archive_manifest.json'))
        assert set(manifest['files']) == {root.name + '/' + name for name in local}
        for name, path in local.items():
            assert archive.read(root.name + '/' + name) == path.read_bytes()
    return verified


def executable_zip_roundtrip():
    archive = ATTEMPT / 'fixture_bundle.zip'
    write_zip(archive, sealed(fixture_files()))
    root = ATTEMPT / 'actual_zip_entry'
    result = subprocess.run([str(CPU_PYTHON), '-B', str(archive), '--output', str(root), '--device', 'cpu'],
                            capture_output=True, text=True, timeout=45)
    (ATTEMPT / 'actual_zip_entry_console.txt').write_text(result.stdout + result.stderr)
    assert result.returncode == 0, result.stderr + result.stdout
    report = io.read(root, 'results/run_report.json')
    assert report['status'] == driver.STATUS
    assert report['fit_goal_met'] == {'control': False, 'lower_lr': False}
    assert report['winner_selected'] is False and report['source_step69_fit_goal_met'] is False
    assert len(report['commands']) == 3
    for record in report['commands']:
        assert record['child_started'] and record['child_exit_observed'] and record['returncode'] == 0
        assert record['cleanup_error'] is None
    assert report['environment']['ready'] is True
    assert report['environment']['device'] == {'type': 'cpu', 'explicitly_requested': True}
    verified = assert_complete_archive(root)
    assert io.package_check(root) == report['immutable_before'] == report['immutable_after']
    assert result.stdout.index(driver.STATUS) > result.stdout.index('EXPLICIT_HANDOFF_FIXTURE_NO_CHECKPOINT_INFERENCE')
    assert 'scp llm-60:' in result.stdout and 'verify ' in result.stdout
    return {'fixture_only': True, 'actual_zip_entry': True, 'owned_children': 3,
            'fit_false_retained': True, 'full_archive_files': verified['file_count'],
            'outer_sha256': verified['sha256'], 'actual_dependency_probe': report['environment']['packages']}


def reject_before_extraction():
    payload = sealed(fixture_files())
    cases = {}
    malformed = dict(payload); malformed['reference/results/final.pt'] += b'tamper'
    cases['payload_hash'] = (malformed, None)
    cases['extra_file'] = (payload, ('unexpected.txt', b'extra'))
    cases['duplicate_file'] = (payload, ('run.py', payload['run.py']))
    cases['traversal'] = (payload, ('../escape', b'no'))
    symlink = ZipInfo('link'); symlink.create_system = 3; symlink.external_attr = (stat.S_IFLNK | 0o777) << 16
    cases['symlink'] = (payload, (symlink, b'run.py'))
    for name, (files, extra) in cases.items():
        archive = ATTEMPT / (name + '.zip'); target = ATTEMPT / (name + '_install')
        write_zip(archive, files, extra)
        reject(lambda: installer.install_archive(archive, target))
        assert not target.exists()
    archive = ATTEMPT / 'valid_installer.zip'; write_zip(archive, payload)
    occupied = ATTEMPT / 'occupied'; occupied.mkdir(); (occupied/'sentinel').write_text('keep')
    reject(lambda: installer.install_archive(archive, occupied))
    assert (occupied/'sentinel').read_text() == 'keep'
    target = ATTEMPT / 'occupied_archive'; (ATTEMPT/'occupied_archive_full.zip').write_bytes(b'keep')
    reject(lambda: installer.install_archive(archive, target))
    assert not target.exists() and (ATTEMPT/'occupied_archive_full.zip').read_bytes() == b'keep'
    return {'invalid_archives': sorted(cases), 'no_destination_created': True, 'occupied_paths_preserved': True}


def incomplete_verification():
    for label, code in (
        ('missing_verification', b"print('EXPLICIT_FIXTURE_EXIT_ZERO_WITHOUT_VERIFICATION')\n"),
        ('false_common_start', fixture_files()['dm70_verify.py'].replace(b"'common_start_verified':True", b"'common_start_verified':False")),
        ('false_runtime', fixture_files()['dm70_verify.py'].replace(b"'strict_runtime_match':True", b"'strict_runtime_match':False")),
    ):
        files = fixture_files(); files['dm70_verify.py'] = code
        root = install_fixture(label, files); result = harness(root)
        assert result.returncode == 1 and driver.STATUS not in result.stdout
        failure = io.read(root, 'results/failure.json')
        assert failure['stage'] == 'fresh_verification' and len(failure['commands_completed']) == 3
        assert all(row['returncode'] == 0 for row in failure['commands_completed'])
        assert_complete_archive(root, '_failure_full.zip')
    return {'exit_zero_without_verification_rejected': True, 'common_start_and_runtime_gates_enforced': True}


def dependency_and_source_failures():
    root = install_fixture('environment_blocked'); result = harness(root, blocked=True)
    assert result.returncode == 2 and driver.STATUS not in result.stdout
    assert io.read(root, 'results/failure.json')['commands_completed'] == []
    assert_complete_archive(root, '_failure_full.zip')
    files = fixture_files()
    files['dm70_worker.py'] += b"\n(root/'reference/results/final.pt').write_bytes(b'EXPLICIT_MUTATION_FIXTURE')\n"
    root = install_fixture('source_mutation', files); result = harness(root)
    assert result.returncode == 1 and not (root/'results/lower_lr').exists()
    failure = io.read(root, 'results/failure.json')
    assert failure['all_bound_files_unchanged'] is False
    assert len(failure['commands_completed']) == 1
    assert_complete_archive(root, '_failure_full.zip')
    return {'blocked_interpreter_archived_without_launch': True, 'source_change_stopped_second_branch': True}


def packaging_failure_preservation():
    root = install_fixture('packaging_failure'); result = harness(root, packaging_failure=True)
    assert result.returncode == 1 and driver.STATUS not in result.stdout
    failure = io.read(root, 'results/failure.json')
    assert failure['stage'] == 'full_archive' and failure['error'] == 'CONTROLLED_PACKAGING_FAILURE'
    assert len(failure['commands_completed']) == 3
    assert (root/'results/control/final.pt').is_file() and (root/'results/lower_lr/final.pt').is_file()
    assert 'STEP70_FAILURE_PACKAGING_ERROR' in result.stderr
    assert not (root.parent/(root.name+'_full.zip')).exists()
    return {'no_console_completion': True, 'primary_error_retained': True, 'all_run_outputs_preserved': True}


def owned_child_timeout_and_reused_code():
    root = ATTEMPT/'owned_timeout'; root.mkdir(); log = root/'child.log'
    error = reject(lambda: driver.execute(root, [sys.executable, '-B', '-c',
        "import os,time;print(os.getpid(),flush=True);time.sleep(10)"], log, timeout_seconds=0.2))
    assert error == 'TimeoutError'
    receipt = io.read(root, 'child.process.json')
    assert receipt['child_started'] and receipt['child_exit_observed'] and receipt['returncode'] != 0
    assert receipt['error_type'] == 'TimeoutError' and receipt['cleanup_error'] is None
    pid = int(log.read_text().strip())
    assert reject(lambda: os.kill(pid, 0)) == 'ProcessLookupError'
    old = ast.parse((ROOT/'work/step69_package/run.py').read_text().replace('STEP69','STEP70').replace('step69','step70'))
    new = ast.parse((PACKAGE/'run.py').read_text())
    for name in ('probe_environment','stop_child','execute'):
        a = next(n for n in old.body if isinstance(n,ast.FunctionDef) and n.name == name)
        b = next(n for n in new.body if isinstance(n,ast.FunctionDef) and n.name == name)
        assert ast.dump(a) == ast.dump(b)
    return {'timeout_child_exit_observed': True, 'owned_process_gone': True,
            'prior_tested_probe_and_process_bodies_unchanged_except_step_labels': True}


if __name__ == '__main__':
    check('executable_zip_and_complete_archive', executable_zip_roundtrip)
    check('unsafe_or_occupied_installs_rejected_before_extraction', reject_before_extraction)
    check('verification_report_and_identity_runtime_gates', incomplete_verification)
    check('dependency_and_reference_mutation_preservation', dependency_and_source_failures)
    check('archive_failure_preserves_run_without_completion', packaging_failure_preservation)
    check('owned_timeout_and_prior_process_code_identity', owned_child_timeout_and_reused_code)
    report = {'status':'STEP70_HANDOFF_CHECKS_PASSED',
              'scope':'Explicit non-learning fixtures test ZIP, orchestration and full preservation. No model training or GPU inference is claimed.',
              'files_sha256':{name:io.sha(PACKAGE/name) for name in ('__main__.py','run.py','bundle_io.py','archive_run.py')},
              'checks':CHECKS}
    io.publish(ATTEMPT/'checks.json', report)
    print('REPORT '+str(ATTEMPT/'checks.json'))
