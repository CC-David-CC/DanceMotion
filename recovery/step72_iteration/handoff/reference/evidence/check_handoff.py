#!/usr/bin/env python3
"""Focused executable-bundle/process tests using explicit non-learning fixtures."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
import tempfile
import time
import warnings
from zipfile import ZIP_STORED, ZipFile, ZipInfo

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / 'work/step69_package'
OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(PACKAGE))
import dm69_io as io


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


installer = load('step69_installer_under_test', PACKAGE / '__main__.py')
driver = load('step69_driver_under_test', PACKAGE / 'run.py')
ATTEMPT = Path(tempfile.mkdtemp(prefix='attempt-', dir=OUTPUT))
CHECKS = []


def check(name, function):
    detail = function()
    CHECKS.append({'name': name, 'status': 'passed', 'detail': detail})
    print('PASS ' + name, flush=True)


def reject(function, message):
    try:
        function()
    except Exception as error:
        return type(error).__name__
    raise AssertionError(message)


def fixture_files():
    result = {name: (PACKAGE / name).read_bytes() for name in ('__main__.py', 'run.py', 'dm69_io.py')}
    result.update({name: b'{}\n' for name in ('input/experiment.json', 'input/sensors.json', 'input/targets.json',
                                          'input/provenance.json', 'input/source_annotations/original.json', 'validation.json')})
    result['input/images/example.png'] = b'EXPLICIT IMAGE PLACEHOLDER FOR HANDOFF TEST ONLY\n'
    result['dm69_train.py'] = b'''import argparse,json
from pathlib import Path
p=argparse.ArgumentParser()
for name in ('input','output','device','phase'): p.add_argument('--'+name,required=True)
a=p.parse_args(); o=Path(a.output)
status='STEP69_FIRST_PHASE_COMPLETE' if a.phase=='first' else 'STEP69_RESUMED_PHASE_COMPLETE'
(o/(a.phase+'_report.json')).write_text(json.dumps({'status':status,'fixture':True}))
if a.phase=='resume':
 (o/'resume_check.json').write_text(json.dumps({'status':'STEP69_CHECKPOINT_RESUME_VERIFIED','fixture':True}))
 (o/'final.pt').write_bytes(b'EXPLICIT NON-MODEL FIXTURE')
print('EXPLICIT_HANDOFF_FIXTURE_NO_LEARNING '+a.phase)
'''
    result['dm69_verify.py'] = b'''import argparse,json
from pathlib import Path
p=argparse.ArgumentParser()
for name in ('input','output','device'): p.add_argument('--'+name,required=True)
a=p.parse_args()
(Path(a.output)/'verification.json').write_text(json.dumps({'status':'STEP69_FINAL_CHECKPOINT_VERIFIED','fit_goal_met':False,'fixture':True}))
print('EXPLICIT_HANDOFF_FIXTURE_NO_CHECKPOINT_INFERENCE')
'''
    result['dm69_review.py'] = b'''def write_review(root, report):
 (root/'results/index.html').write_text('<!doctype html><p>Explicit handoff test fixture; no training.</p>')
'''
    return result


def payload_with_manifest(files):
    result = dict(files)
    result['SHA256SUMS.json'] = io.encoded({name: io.digest(raw) for name, raw in sorted(files.items())})
    return result


def write_zip(path, files, *, extra=None):
    with ZipFile(path, 'w', compression=ZIP_STORED) as archive:
        for name, raw in files.items():
            archive.writestr(name, raw)
        if extra:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', UserWarning)
                archive.writestr(*extra)


def install_fixture(label, files=None):
    path = ATTEMPT / label
    path.mkdir()
    for name, raw in payload_with_manifest(files or fixture_files()).items():
        target = path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    return path


def harness(root, *, blocked=False, package_error=False):
    code = '''import sys
sys.dont_write_bytecode=True
sys.path.insert(0,sys.argv[1])
import run
run.probe_environment=lambda device: {'schema':'explicit.test.environment','requested_device':device,'python':{'version':'fixture','executable':sys.executable},'packages':{},'device':None,'blocked_reasons':REASONS,'ready':READY,'status':STATUS,'fixture':True}
PATCH
raise SystemExit(run.run('cpu'))
'''.replace('REASONS', "['CONTROLLED_DEPENDENCY_ABSENCE']" if blocked else '[]').replace('READY', str(not blocked))
    code = code.replace('STATUS', repr('STEP69_ENVIRONMENT_BLOCKED' if blocked else 'STEP69_ENVIRONMENT_READY'))
    code = code.replace('PATCH', "def fail_archive(*a,**k): raise OSError('CONTROLLED_PACKAGING_FAILURE')\nrun.create_return=fail_archive" if package_error else '')
    return subprocess.run([sys.executable, '-B', '-c', code, str(root)], capture_output=True, text=True, timeout=30)


def archive_integrity():
    files = payload_with_manifest(fixture_files())
    path = ATTEMPT / 'ordinary.zip'
    write_zip(path, files)
    assert io.archive_payload(path) == files
    installed = installer.install_archive(path, ATTEMPT / 'ordinary-install')
    assert {name: p.read_bytes() for name, p in io.files_under(installed).items()} == files
    return {'ordinary_files_exact': len(files)}


def bad_archives():
    files = payload_with_manifest(fixture_files())
    outcomes = {}
    for label, extra in [('traversal', ('../outside.txt', b'bad')), ('duplicate', ('run.py', b'bad')),
                         ('absolute', ('/absolute.txt', b'bad')), ('directory', ('extra/', b''))]:
        archive = ATTEMPT / (label + '.zip')
        write_zip(archive, files, extra=extra)
        target = ATTEMPT / (label + '-install')
        outcomes[label] = reject(lambda: installer.install_archive(archive, target), label + ' ZIP accepted')
        assert not target.exists()
    archive = ATTEMPT / 'symlink.zip'
    entry = ZipInfo('linked.txt')
    entry.create_system = 3
    entry.external_attr = (stat.S_IFLNK | 0o777) << 16
    write_zip(archive, files, extra=(entry, b'outside'))
    outcomes['symlink'] = reject(lambda: io.archive_payload(archive), 'Symlink ZIP accepted')
    mutated = dict(files)
    mutated['input/targets.json'] = b'{"changed":true}\n'
    archive = ATTEMPT / 'hash-mismatch.zip'
    write_zip(archive, mutated)
    target = ATTEMPT / 'hash-mismatch-install'
    outcomes['hash'] = reject(lambda: installer.install_archive(archive, target), 'Modified payload accepted')
    assert not target.exists()
    archive = ATTEMPT / 'crc-mismatch.zip'
    write_zip(archive, files)
    with ZipFile(archive) as z:
        entry = z.getinfo('input/images/example.png')
        offset = entry.header_offset + 30 + len(entry.filename.encode()) + len(entry.extra)
    raw = bytearray(archive.read_bytes()); raw[offset] ^= 1; archive.write_bytes(raw)
    outcomes['crc'] = reject(lambda: io.archive_payload(archive), 'CRC mutation accepted')
    return outcomes


def preserve_occupied():
    archive = ATTEMPT / 'ordinary.zip'
    directory = ATTEMPT / 'occupied'; directory.mkdir()
    marker = directory / 'keep.txt'; marker.write_bytes(b'preserve')
    reject(lambda: installer.install_archive(archive, directory), 'Existing output directory reused')
    assert marker.read_bytes() == b'preserve' and len(list(directory.iterdir())) == 1
    empty = ATTEMPT / 'occupied-empty'; empty.mkdir()
    reject(lambda: installer.install_archive(archive, empty), 'Existing empty directory reused')
    link = ATTEMPT / 'output-parent-link'; link.symlink_to(directory, target_is_directory=True)
    reject(lambda: installer.install_archive(archive, link / 'new'), 'Symlink ancestor accepted')
    assert not (directory / 'new').exists()
    return {'nonempty_and_empty_directories_preserved': True, 'symlink_parent_rejected': True}


def actual_zip_entry():
    files = fixture_files()
    files['run.py'] = b'''import argparse,json,sys
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument('--device',required=True); a=p.parse_args()
(Path(__file__).parent/'entry_observed.json').write_text(json.dumps({'device':a.device,'python':sys.executable,'dont_write_bytecode':sys.dont_write_bytecode,'fixture':True}))
'''
    archive = ATTEMPT / 'entry-fixture.zip'; write_zip(archive, payload_with_manifest(files))
    root = ATTEMPT / 'entry-run'
    result = subprocess.run([sys.executable, '-B', str(archive), '--output', str(root), '--device', 'cuda'],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    observed = io.read(root, 'entry_observed.json')
    assert observed['device'] == 'cuda:0' and observed['python'] == sys.executable and observed['dont_write_bytecode'] is True
    return {'actual_zip_main_executed': True, 'exact_python_retained': True, 'cuda_alias_normalized': True,
            'runner_was_explicit_test_fixture': True}


def device_contract():
    assert io.normalize_device('cpu') == 'cpu'
    assert io.normalize_device('cuda:0') == 'cuda:0'
    assert io.normalize_device('cuda') == 'cuda:0'
    root = ATTEMPT / 'unsupported-device-run'
    result = subprocess.run([sys.executable, '-B', str(ATTEMPT / 'entry-fixture.zip'),
                             '--output', str(root), '--device', 'cuda:1'],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode != 0 and not root.exists(), result.stdout + result.stderr
    assert 'first visible CUDA device only' in result.stderr
    return {'cuda_1_rejected_by_actual_zip_before_extraction': True,
            'accepted_devices_match_frozen_worker_contract': ['cpu', 'cuda:0'], 'cuda_alias': 'cuda:0'}


def atomic_and_json():
    path = ATTEMPT / 'atomic.json'
    io.publish(path, {'first': True})
    expected = path.read_bytes()
    reject(lambda: io.publish(path, {'second': True}), 'Publication overwrote existing output')
    assert path.read_bytes() == expected
    assert not list(ATTEMPT.glob('.step69-publish-*'))
    for raw in ('{"a":1,"a":2}', '{"x":NaN}', '{"x":Infinity}', '{"x":1e10000}'):
        reject(lambda raw=raw: io.strict_json(raw), 'Invalid JSON accepted')
    return {'existing_output_preserved': True, 'incomplete_temporary_publications_removed': True,
            'duplicate_and_nonfinite_json_rejected': 4}


def partial_return():
    root = install_fixture('partial-return')
    results = root / 'results'; results.mkdir()
    samples = {'failure.json': b'{"truncated":', 'first.log': b'partial native bytes\xff\x00',
               'midpoint.pt': b'MIDPOINT FIXTURE', 'reference_next.pt': b'REFERENCE FIXTURE',
               'final.pt': b'FINAL FIXTURE'}
    for name, raw in samples.items(): (results / name).write_bytes(raw)
    before = {name: io.sha(path) for name, path in io.files_under(root).items()}
    archive = io.create_return(root, successful=False, status='EXPLICIT_PARTIAL_FIXTURE')
    with ZipFile(archive) as z:
        assert z.testzip() is None
        manifest = io.strict_json(z.read('return_manifest.json'))
        assert manifest['successful_execution'] is False
        assert set(manifest['omitted_files']) == {'input/images/example.png', 'input/source_annotations/original.json',
                                                 'results/midpoint.pt', 'results/reference_next.pt'}
        for name, raw in samples.items():
            path = 'results/' + name
            if path in manifest['omitted_files']:
                assert manifest['omitted_files'][path]['sha256'] == io.digest(raw)
                assert manifest['omitted_files'][path]['local_path'] == str((root / path).resolve())
            else:
                assert z.read(path) == raw
        assert 'results/final.pt' in z.namelist()
    reject(lambda: io.create_return(root, successful=False, status='x'), 'Existing return archive overwritten')
    assert all(io.sha(root / name) == value for name, value in before.items())
    return {'malformed_json_and_raw_partial_log_preserved': True, 'explicit_omissions': 4,
            'final_checkpoint_fixture_included': True, 'source_bytes_unchanged': True}


def process_outcomes():
    root = ATTEMPT / 'processes'; root.mkdir()
    ok = driver.execute(root, [sys.executable, '-B', '-c', "print('owned child output')"], root / 'success.log')
    assert ok['child_exit_observed'] and ok['returncode'] == 0
    reject(lambda: driver.execute(root, [sys.executable, '-B', '-c', "print('preserved failure');raise SystemExit(7)"],
                                  root / 'nonzero.log'), 'Nonzero child treated as success')
    failed = io.read(root, 'nonzero.process.json')
    assert failed['returncode'] == 7 and failed['child_exit_observed'] and 'preserved failure' in (root / 'nonzero.log').read_text()
    reject(lambda: driver.execute(root, [sys.executable, '-B', '-c', 'import time;time.sleep(30)'],
                                  root / 'timeout.log', timeout_seconds=0.3), 'Timed out child treated as success')
    timeout = io.read(root, 'timeout.process.json')
    assert timeout['child_exit_observed'] and timeout['returncode'] != 0 and timeout['error_type'] == 'TimeoutError'
    reject(lambda: driver.execute(root, [str(root / 'missing-executable')], root / 'not-started.log'), 'Missing executable accepted')
    missing = io.read(root, 'not-started.process.json')
    assert missing['child_started'] is False and missing['child_exit_observed'] is False
    return {'success_nonzero_timeout_and_launch_failure_receipts_checked': 4,
            'timeout_child_exit_observed': True}


def keyboard_interrupt():
    root = ATTEMPT / 'interrupted'; root.mkdir()
    child_code = "from pathlib import Path;import os,time;Path('child.pid').write_text(str(os.getpid()));print('CHILD_READY',flush=True);time.sleep(30)"
    code = '''import sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
import run
try:
 run.execute(Path(sys.argv[2]),[sys.executable,'-B','-c',sys.argv[3]],Path(sys.argv[2])/'interrupt.log')
except KeyboardInterrupt:
 raise SystemExit(130)
'''
    harness_process = subprocess.Popen([sys.executable, '-B', '-c', code, str(PACKAGE), str(root), child_code],
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
    child_pid = None
    try:
        deadline = time.monotonic() + 10
        while not (root / 'child.pid').is_file() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert (root / 'child.pid').is_file(), 'Owned child did not start in time'
        child_pid = int((root / 'child.pid').read_text())
        os.kill(harness_process.pid, signal.SIGINT)
        output, _ = harness_process.communicate(timeout=10)
        assert harness_process.returncode == 130, output.decode(errors='replace')
        receipt = io.read(root, 'interrupt.process.json')
        assert receipt['error_type'] == 'KeyboardInterrupt' and receipt['child_exit_observed'] and receipt['returncode'] != 0
        try:
            os.kill(child_pid, 0)
        except ProcessLookupError:
            pass
        else:
            raise AssertionError('Interrupted child was left running')
    finally:
        if harness_process.poll() is None:
            os.killpg(harness_process.pid, signal.SIGKILL)
            harness_process.wait()
        if child_pid is not None:
            try: os.kill(child_pid, signal.SIGKILL)
            except ProcessLookupError: pass
    return {'actual_SIGINT_sent_to_owned_test_driver': True, 'owned_child_stopped_and_reaped': True,
            'no_success_status': True}


def blocked_driver():
    root = install_fixture('blocked-driver')
    result = harness(root, blocked=True)
    assert result.returncode == 2, result.stderr
    failure = io.read(root / 'results', 'failure.json')
    assert failure['status'] == 'STEP69_ENVIRONMENT_BLOCKED' and failure['error_type'] == 'EnvironmentBlocked'
    assert failure['commands_completed'] == [] and failure['all_bound_files_unchanged'] is True
    assert (root / io.FAILURE_RETURN).is_file() and not (root / io.SUCCESS_RETURN).exists()
    assert driver.STATUS not in result.stdout
    return {'controlled_missing_dependency_generates_readable_failure_return': True, 'child_launches': 0,
            'environment_probe_was_explicit_fixture': True}


def negative_fit_completion():
    root = install_fixture('negative-fit-fixture')
    result = harness(root)
    assert result.returncode == 0, result.stderr
    report = io.read(root / 'results', 'run_report.json')
    assert report['status'] == driver.STATUS and report['fit_goal_met'] is False
    assert len(report['commands']) == 3 and all(c['child_exit_observed'] and c['returncode'] == 0 for c in report['commands'])
    assert report['immutable_before'] == report['immutable_after'] and report['independent_generalization_test'] is False
    assert (root / io.SUCCESS_RETURN).is_file() and not (root / io.FAILURE_RETURN).exists()
    return {'execution_completion_separate_from_negative_fit_outcome': True, 'owned_child_launches': 3,
            'training_and_verification_workers_were_explicit_nonlearning_fixtures': True}


def missing_verification():
    files = fixture_files()
    files['dm69_verify.py'] = b"print('EXPLICIT_FIXTURE_EXIT_ZERO_WITHOUT_VERIFICATION_FILE')\n"
    root = install_fixture('missing-verification', files)
    result = harness(root)
    assert result.returncode == 1 and driver.STATUS not in result.stdout
    failure = io.read(root / 'results', 'failure.json')
    assert failure['error_type'] == 'ValueError' and 'verification.json' in failure['error']
    assert (root / io.FAILURE_RETURN).is_file() and not (root / io.SUCCESS_RETURN).exists()
    return {'zero_child_exit_without_required_verification_never_claims_completion': True,
            'workers_were_explicit_nonlearning_fixtures': True}


def mutation_guard():
    files = fixture_files()
    files['dm69_train.py'] += b"\nif a.phase=='first': (Path(a.input)/'targets.json').write_text('CONTROLLED_MUTATION')\n"
    root = install_fixture('mutated-input', files)
    result = harness(root)
    assert result.returncode == 1 and driver.STATUS not in result.stdout
    failure = io.read(root / 'results', 'failure.json')
    assert failure['all_bound_files_unchanged'] is False and len(failure['commands_completed']) == 1
    assert not (root / 'results/resume.log').exists()
    assert (root / io.FAILURE_RETURN).is_file()
    return {'input_change_detected_before_resume_child': True, 'mutated_fixture_and_failure_preserved': True}


def packaging_does_not_mask():
    root = install_fixture('packaging-failure')
    result = harness(root, blocked=True, package_error=True)
    assert result.returncode == 2 and 'STEP69_STOP EnvironmentBlocked: CONTROLLED_DEPENDENCY_ABSENCE' in result.stderr
    assert 'STEP69_FAILURE_PACKAGING_ERROR OSError: CONTROLLED_PACKAGING_FAILURE' in result.stderr
    failure = io.read(root / 'results', 'failure.json')
    assert failure['error_type'] == 'EnvironmentBlocked' and failure['error'] == 'CONTROLLED_DEPENDENCY_ABSENCE'
    return {'original_error_and_exit_code_preserved_after_controlled_archive_error': True}


if __name__ == '__main__':
    try:
        for name, function in [
            ('ordinary_zip_exact_install', archive_integrity), ('unsafe_corrupt_zip_rejection', bad_archives),
            ('occupied_output_preserved', preserve_occupied), ('actual_executable_zip_entry', actual_zip_entry),
            ('single_visible_device_contract', device_contract),
            ('atomic_create_only_and_strict_json', atomic_and_json), ('raw_partial_failure_archive', partial_return),
            ('owned_process_outcomes', process_outcomes), ('owned_process_keyboard_interrupt', keyboard_interrupt),
            ('blocked_dependency_handoff_fixture', blocked_driver), ('negative_fit_completion_fixture', negative_fit_completion),
            ('missing_verification_fixture', missing_verification), ('input_mutation_fixture', mutation_guard),
            ('secondary_packaging_failure_fixture', packaging_does_not_mask),
        ]:
            check(name, function)
        report = {'schema': 'dancemotion.step69.handoff_tests.v1', 'status': 'STEP69_HANDOFF_CHECKS_PASSED',
                  'check_groups': len(CHECKS), 'checks': CHECKS,
                  'tested_source_sha256': {name: io.sha(PACKAGE / name) for name in ('__main__.py', 'run.py', 'dm69_io.py')},
                  'test_script_sha256': io.sha(Path(__file__)), 'artifact_directory': str(ATTEMPT),
                  'scope': 'Real ZIP/file/process behavior with explicitly constructed metadata and nonlearning workers. No real image decode, model optimization, CUDA use or checkpoint inference is claimed.'}
        io.publish(ATTEMPT / 'checks.json', report)
        print('STEP69_HANDOFF_CHECKS_PASSED ' + str(ATTEMPT / 'checks.json'), flush=True)
    except BaseException as error:
        io.publish(ATTEMPT / 'test_failure.json', {'error_type': type(error).__name__, 'error': str(error), 'checks_completed': CHECKS})
        raise
