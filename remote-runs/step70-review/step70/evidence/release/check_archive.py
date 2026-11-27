"""Five focused full-run-archive test groups; no model computation is involved."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
from unittest.mock import patch
import warnings
from zipfile import ZipFile

sys.dont_write_bytecode = True
BASE = Path(__file__).resolve().parent
SCRIPT = BASE.parent / 'step70_package/archive_run.py'
spec = importlib.util.spec_from_file_location('step70_full_archive', SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def state(root):
    return {p.relative_to(root).as_posix(): sha(p) for p in root.rglob('*')
            if p.is_file() and not p.is_symlink()}


def expect_failure(function, label):
    try:
        function()
    except Exception as error:
        return {'case': label, 'exception_type': type(error).__name__, 'message': str(error)}
    raise AssertionError('Expected failure: ' + label)


def fixture(parent, name):
    case = parent / name; case.mkdir()
    run = case / 'step70'
    (run / 'input/images').mkdir(parents=True)
    (run / 'results').mkdir()
    (run / 'empty-directory').mkdir()
    (run / 'input/experiment.json').write_bytes(b'{"explicit_archive_test_fixture": true}\n')
    (run / 'input/images/sample.png').write_bytes(b'ARCHIVE_BYTE_FIXTURE_NOT_AN_IMAGE\0' * 257)
    (run / 'results/midpoint.pt').write_bytes(b'EXPLICIT_ARCHIVE_FIXTURE_MIDPOINT\0' * 97)
    (run / 'results/reference_next.pt').write_bytes(b'EXPLICIT_ARCHIVE_FIXTURE_REFERENCE\0' * 103)
    (run / 'results/final.pt').write_bytes(b'EXPLICIT_ARCHIVE_FIXTURE_FINAL\0' * 113)
    (run / 'results/run_report.json').write_bytes(b'RAW_PARTIAL_JSON_IS_ARCHIVED_TOO{')
    shutil.copyfile(SCRIPT, run / 'archive_run.py')
    (run / 'archive_run.py').chmod(0o755)
    with ZipFile(run / 'learning_step70_return.zip', 'x') as archive:
        archive.writestr('fixture.txt', b'Previous return is included as ordinary bytes.')
    return case, run


def no_temporaries(case):
    assert list(case.glob('.full-run-*')) == []


def cli(*args):
    result = subprocess.run([sys.executable, '-B', str(SCRIPT), *map(str, args)],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, (result.returncode, result.stdout, result.stderr)
    return json.loads(result.stdout)


def rewrite(source, destination, change):
    with ZipFile(source) as archive:
        members = [(copy.copy(info), archive.read(info)) for info in archive.infolist()]
    members = change(members)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        with ZipFile(destination, 'x') as archive:
            for info, raw in members:
                archive.writestr(info, raw)


def main():
    work = Path(tempfile.mkdtemp(prefix='attempt-', dir=BASE))
    checks = []

    # 1. Exercise the actual CLI on a complete run, then a receiver-side copy.
    case, run = fixture(work, 'roundtrip')
    original = state(run)
    archive = case / 'full.zip'
    created = cli('create', '--run', run, '--archive', archive)
    copied = case / 'received.zip'; shutil.copyfile(archive, copied)
    verified = cli('verify', copied)
    assert created['status'] == 'FULL_RUN_ARCHIVE_CREATED'
    assert verified['status'] == 'FULL_RUN_ARCHIVE_VERIFIED'
    assert created['sha256'] == verified['sha256'] == sha(archive) == sha(copied)
    assert created['file_count'] == len(original) == 8
    assert state(run) == original
    with ZipFile(copied) as zipped:
        manifest = json.loads(zipped.read('archive_manifest.json'))
        assert set(manifest['files']) == {'step70/' + name for name in original}
        assert 'step70/empty-directory/' in zipped.namelist()
        assert manifest['files']['step70/archive_run.py']['mode'] == 0o755
        for name, expected in original.items():
            assert hashlib.sha256(zipped.read('step70/' + name)).hexdigest() == expected
    no_temporaries(case)
    checks.append({'group': 'complete_actual_cli_and_receiver_copy', 'passed': True,
                   'file_count': len(original), 'includes_midpoint_reference_final_inputs_and_prior_return': True,
                   'empty_directory_and_permission_metadata_preserved': True,
                   'outer_sha256_matches_after_copy': True})

    # 2. Source/destination boundary failures preserve the caller's files.
    case, run = fixture(work, 'boundaries')
    original = state(run)
    occupied = case / 'occupied.zip'; occupied.write_bytes(b'PRESERVE_EXISTING_ARCHIVE')
    failures = [expect_failure(lambda: module.create_archive(run, occupied), 'occupied output'),
                expect_failure(lambda: module.create_archive(run, run / 'nested.zip'), 'archive inside run')]
    assert occupied.read_bytes() == b'PRESERVE_EXISTING_ARCHIVE' and state(run) == original
    symlink = run / 'input/symlink'; symlink.symlink_to(run / 'results/final.pt')
    failures.append(expect_failure(lambda: module.create_archive(run, case / 'symlink.zip'), 'source symlink'))
    assert symlink.is_symlink(); symlink.unlink()
    fifo = run / 'input/fifo'; os.mkfifo(fifo)
    failures.append(expect_failure(lambda: module.create_archive(run, case / 'fifo.zip'), 'source special file'))
    assert fifo.exists(); fifo.unlink()
    assert state(run) == original and not (run / 'nested.zip').exists()
    assert not (case / 'symlink.zip').exists() and not (case / 'fifo.zip').exists()
    no_temporaries(case)
    checks.append({'group': 'occupied_and_invalid_boundaries', 'passed': True, 'failures': failures})

    # 3. A receiver rejects valid-CRC content tampering and structural corruption.
    case = work / 'corruption'; case.mkdir()
    bad_content = case / 'content.zip'
    rewrite(archive, bad_content, lambda rows: [(info, raw + b'CHANGED' if info.filename == 'step70/results/final.pt' else raw)
                                               for info, raw in rows])
    extra = case / 'extra.zip'
    rewrite(archive, extra, lambda rows: rows + [(module.zip_info('step70/unlisted.txt', 0o644), b'UNLISTED')])
    unsafe = case / 'unsafe.zip'
    rewrite(archive, unsafe, lambda rows: rows + [(module.zip_info('../escape.txt', 0o644), b'UNSAFE_NAME')])
    duplicate = case / 'duplicate.zip'
    rewrite(archive, duplicate, lambda rows: rows + [(copy.copy(rows[-1][0]), rows[-1][1])])
    broken_crc = case / 'crc.zip'
    raw = bytearray(archive.read_bytes())
    with ZipFile(archive) as zipped:
        info = zipped.getinfo('step70/input/images/sample.png')
        name_size, extra_size = struct.unpack_from('<HH', raw, info.header_offset + 26)
        data_at = info.header_offset + 30 + name_size + extra_size
        raw[data_at + info.compress_size // 2] ^= 0x20
    broken_crc.write_bytes(raw)
    failures = [expect_failure(lambda p=p: module.verify_archive(p), p.stem)
                for p in (bad_content, extra, unsafe, duplicate, broken_crc)]
    assert not (work / 'escape.txt').exists()
    checks.append({'group': 'copied_archive_content_and_structure_corruption', 'passed': True, 'failures': failures})

    # 4. Deterministically change source bytes/inventory after ZIP readback but
    # before the final source check. No output is published; mutations remain.
    failures = []
    original_verify = module.verify_archive
    for kind in ('bytes', 'inventory'):
        case, run = fixture(work, 'source-change-' + kind)
        output = case / 'full.zip'
        target = run / 'results/final.pt' if kind == 'bytes' else run / 'results/new-evidence.txt'
        changed = b'EXTERNAL_WRITER_CHANGE_RETAINED'

        def change_after_readback(path, target=target):
            result = original_verify(path)
            target.write_bytes(changed)
            return result

        with patch.object(module, 'verify_archive', side_effect=change_after_readback):
            failures.append(expect_failure(lambda: module.create_archive(run, output), 'source ' + kind + ' change'))
        assert target.read_bytes() == changed and not output.exists()
        no_temporaries(case)
    checks.append({'group': 'source_changes_prevent_publication', 'passed': True, 'failures': failures})

    # 5. Failed readback cleans temporary output; a publication race cannot
    # replace another writer's destination. Neither case rewrites the source.
    case, run = fixture(work, 'failed-publication')
    original = state(run); output = case / 'full.zip'
    with patch.object(module, 'verify_archive', side_effect=OSError('Explicit test readback failure')):
        injected = expect_failure(lambda: module.create_archive(run, output), 'readback failure')
    assert state(run) == original and not output.exists(); no_temporaries(case)
    real_link = os.link

    def occupied_during_link(source, destination, **kwargs):
        Path(destination).write_bytes(b'OTHER_WRITER_DESTINATION')
        return real_link(source, destination, **kwargs)

    with patch.object(module.os, 'link', side_effect=occupied_during_link):
        raced = expect_failure(lambda: module.create_archive(run, output), 'create-only publication race')
    assert output.read_bytes() == b'OTHER_WRITER_DESTINATION' and state(run) == original
    no_temporaries(case)
    checks.append({'group': 'failure_cleanup_and_atomic_no_replace', 'passed': True,
                   'failures': [injected, raced]})

    report = {'schema': 'dancemotion.full_run_archive.tests.v1', 'status': 'FULL_RUN_ARCHIVE_CHECKS_PASSED',
              'check_groups': len(checks), 'checks': checks,
              'archive_script_sha256': sha(SCRIPT), 'test_script_sha256': sha(Path(__file__)),
              'python_version': sys.version, 'artifact_directory': str(work),
              'scope': 'Actual standard-library filesystem, ZIP, CLI, hashing and failure behavior using explicit byte fixtures. No model or GPU computation.',
              'not_executed': ['SSH', 'SCP', 'remote-host deletion', 'Torch', 'checkpoint numerical interpretation']}
    (work / 'checks.json').write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + '\n')
    print(json.dumps({'status': report['status'], 'check_groups': len(checks),
                      'report': str(work / 'checks.json'), 'report_sha256': sha(work / 'checks.json'),
                      'archive_script_sha256': report['archive_script_sha256']}, indent=2))


if __name__ == '__main__':
    main()
