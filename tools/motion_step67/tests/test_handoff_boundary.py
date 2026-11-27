"""Step67 filesystem and actual short-child boundary tests; no native engines."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
from zipfile import ZipFile

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--package', type=Path, default=HERE.parent / 'step67_package')
parser.add_argument('--project', type=Path, default=HERE.parent / 'step67_test_project',
                    help='Read-only authentic input closure used for temporary filesystem copies')
parser.add_argument('--output', type=Path)
ARGS, _ = parser.parse_known_args()
PACKAGE = ARGS.package.resolve()
PROJECT = ARGS.project.resolve()
if ARGS.output is not None:
    raw = ARGS.output.expanduser()
    ARGS.output = raw.resolve()
    if raw.is_symlink() or ARGS.output.is_relative_to(PACKAGE) or ARGS.output.is_relative_to(PROJECT):
        parser.error('--output must be outside the immutable package and reference project')
    if ARGS.output.exists():
        parser.error('--output already exists; preserve the previous test receipt')

sys.path.insert(0, str(PACKAGE))
import dm67_common as common
import dm67_install as installer
import dm67_io as boundary
import run as runner

MIGRATION = installer.specification()
FILES = common.expected_files(False)
ORDER = list(MIGRATION['files'])
OLD = {name: (PACKAGE / row['fixture']).read_bytes() for name, row in MIGRATION['files'].items()}
NEW = {name: (PACKAGE / row['payload']).read_bytes() for name, row in MIGRATION['files'].items()}
# An actual separately produced cold-source receipt is copied only as installation
# input. These tests do not rerun or claim the scientific checks named in it.
PREPARED = json.loads((PACKAGE / 'evidence/cold_source_preflight.json').read_text())


class Fixture(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='dm67-boundary-fixture-')
        self.addCleanup(self.temporary.cleanup)
        self.project = Path(self.temporary.name)
        for relative, expected in FILES.items():
            source = PACKAGE / MIGRATION['files'][relative]['fixture'] if relative in MIGRATION['files'] else PROJECT / relative
            self.assertEqual(boundary.sha(source), expected)
            destination = self.project / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)

    def call_install(self):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return installer.install(self.project, PREPARED)

    def assert_original(self, except_names=()):
        for relative, raw in OLD.items():
            if relative not in except_names:
                self.assertEqual((self.project / relative).read_bytes(), raw, relative)

    def assert_backup(self):
        backups = list((self.project / 'data/source_backups').glob('step67-recording-lineage-*'))
        self.assertEqual(len(backups), 1)
        for relative, raw in OLD.items():
            self.assertEqual((backups[0] / relative).read_bytes(), raw)
        self.assertEqual(json.loads((backups[0] / 'migration.json').read_text()), MIGRATION)


class MigrationBoundary(Fixture):
    def test_exact_install_backups_receipt_and_idempotent_reuse(self):
        self.assertFalse(installer.current(self.project))
        receipt = self.call_install()
        self.assertTrue(installer.current(self.project))
        for relative, raw in NEW.items():
            self.assertEqual((self.project / relative).read_bytes(), raw)
        self.assert_backup()
        snapshot = {p.relative_to(self.project).as_posix(): (boundary.sha(p), p.stat().st_mtime_ns)
                    for p in self.project.rglob('*') if p.is_file()}
        self.assertEqual(self.call_install(), receipt)
        self.assertEqual(snapshot, {p.relative_to(self.project).as_posix(): (boundary.sha(p), p.stat().st_mtime_ns)
                                    for p in self.project.rglob('*') if p.is_file()})

    def test_local_source_edit_is_preserved_without_publication(self):
        relative = ORDER[0]
        raw = OLD[relative] + b'\n# constructed local-edit fixture\n'
        (self.project / relative).write_bytes(raw)
        with self.assertRaisesRegex(ValueError, 'preserve the local edit'):
            self.call_install()
        self.assertEqual((self.project / relative).read_bytes(), raw)
        self.assert_original([relative])
        self.assertFalse((self.project / 'data/source_backups').exists())
        self.assertFalse((self.project / common.RECEIPT).exists())

    def test_partial_migration_is_rejected_without_changes(self):
        (self.project / ORDER[0]).write_bytes(NEW[ORDER[0]])
        with self.assertRaisesRegex(ValueError, 'Partial source migration'):
            self.call_install()
        self.assertEqual((self.project / ORDER[0]).read_bytes(), NEW[ORDER[0]])
        self.assert_original([ORDER[0]])
        self.assertFalse((self.project / 'data/source_backups').exists())

    def test_corrupted_backup_invalidates_installed_receipt(self):
        receipt = self.call_install()
        backup = self.project / receipt['backup_directory'] / ORDER[0]
        backup.write_bytes(b'constructed changed backup')
        with self.assertRaisesRegex(ValueError, 'Original source backup differs'):
            installer.current(self.project)
        for relative, raw in NEW.items():
            self.assertEqual((self.project / relative).read_bytes(), raw)

    def fault_during_last_commit(self, mutation):
        original_atomic = installer.atomic_bytes
        altered = ORDER[-2]
        def fault(path, raw, replace=False):
            if path == self.project / ORDER[-1] and replace and raw == NEW[ORDER[-1]]:
                mutation(self.project / altered)
                raise OSError('constructed publication failure')
            return original_atomic(path, raw, replace=replace)
        with patch.object(installer, 'atomic_bytes', fault):
            with self.assertRaisesRegex(OSError, 'constructed publication failure'):
                self.call_install()
        self.assertFalse((self.project / common.RECEIPT).exists())
        self.assert_backup()
        return altered

    def test_mid_commit_failure_restores_all_owned_source_bytes(self):
        self.fault_during_last_commit(lambda path: None)
        self.assert_original()
        self.assertFalse(installer.current(self.project))

    def test_concurrent_source_deletion_preserved_other_sources_restored(self):
        altered = self.fault_during_last_commit(lambda path: path.unlink())
        self.assertFalse((self.project / altered).exists())
        self.assert_original([altered])

    def test_concurrent_source_edit_preserved_other_sources_restored(self):
        value = b'constructed concurrent user edit\n'
        altered = self.fault_during_last_commit(lambda path: path.write_bytes(value))
        self.assertEqual((self.project / altered).read_bytes(), value)
        self.assert_original([altered])

    def receipt_fault(self, changed):
        original_current = installer.current
        calls = 0
        def fault(root):
            nonlocal calls
            calls += 1
            if calls == 2:
                path = root / common.RECEIPT
                self.assertTrue(path.is_file())
                if changed:
                    path.write_bytes(b'constructed concurrent receipt edit\n')
                else:
                    path.unlink()
            return original_current(root)
        with patch.object(installer, 'current', fault):
            with self.assertRaises((ValueError, KeyError)):
                self.call_install()
        self.assertEqual(calls, 2)
        self.assert_original()
        self.assert_backup()
        return self.project / common.RECEIPT

    def test_missing_receipt_during_final_check_does_not_abort_rollback(self):
        path = self.receipt_fault(False)
        self.assertFalse(path.exists())

    def test_changed_receipt_during_final_check_is_preserved_with_source_rollback(self):
        path = self.receipt_fault(True)
        self.assertEqual(path.read_bytes(), b'constructed concurrent receipt edit\n')


class ReturnBoundary(Fixture):
    def test_partial_native_bytes_are_collected_and_archived_without_success_claim(self):
        self.call_install()
        staged_package = self.project / common.PACKAGE
        shutil.copytree(PACKAGE, staged_package, ignore=shutil.ignore_patterns('__pycache__'))
        samples = {
            common.WORK + '/failure.json': b'{"status":"STEP67_FAILED","test_fixture":true}\n',
            common.WORK + '/unfinished_import.log': b'constructed partial output\n',
            'data/capture_step67_synchronous_fixed/annotations.json': b'{"images": [',
            'data/capture_step67_synchronous_fixed/report.json': b'{broken',
            'renders/capture_step67_synchronous_fixed/camera_0001.png': b'NOT A NATIVE IMAGE: partial byte fixture',
        }
        for relative, raw in samples.items():
            destination = self.project / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(raw)
        blend = self.project / common.case_paths('synchronous')['blend']
        blend.parent.mkdir(parents=True, exist_ok=True)
        blend.write_bytes(b'NOT A BLENDER FILE: exclusion fixture')
        with patch.object(runner, 'HERE', staged_package):
            paths = runner.collect_paths(self.project)
        self.assertTrue(set(samples).issubset(paths))
        self.assertNotIn(blend.relative_to(self.project).as_posix(), paths)
        archive = boundary.create_return(self.project, common.FAILURE_RETURN, paths,
                                         prior_files=common.expected_files(True),
                                         scope='Constructed failure-publication mechanics only; no native capture success.')
        before = archive.read_bytes()
        with ZipFile(archive) as zipped:
            self.assertIsNone(zipped.testzip())
            names = zipped.namelist()
            self.assertEqual(len(names), len(set(names)))
            manifest = json.loads(zipped.read('return_manifest.json'))
            self.assertEqual(set(names), set(paths) | {'return_manifest.json'})
            for name, expected in manifest['files'].items():
                self.assertEqual(boundary.digest(zipped.read(name)), expected)
            for name, raw in samples.items():
                self.assertEqual(zipped.read(name), raw)
            self.assertNotIn(common.WORK + '/report.json', names)
        with self.assertRaises(FileExistsError):
            boundary.create_return(self.project, common.FAILURE_RETURN, paths, prior_files={}, scope='repeat')
        self.assertEqual(archive.read_bytes(), before)
        for name, raw in samples.items():
            self.assertEqual((self.project / name).read_bytes(), raw)

    def test_return_detects_source_mutation_during_archive_write(self):
        relative = 'data/constructed_partial.log'
        source = self.project / relative
        source.write_bytes(b'original constructed bytes')
        original = ZipFile.write
        def changed_write(archive, filename, arcname=None, *args, **kwargs):
            source.write_bytes(b'concurrent changed bytes')
            return original(archive, filename, arcname, *args, **kwargs)
        with patch.object(ZipFile, 'write', changed_write):
            with self.assertRaisesRegex(ValueError, 'Return file differs'):
                boundary.create_return(self.project, common.FAILURE_RETURN, [relative], prior_files={}, scope='mutation fixture')
        self.assertEqual(source.read_bytes(), b'concurrent changed bytes')


HARNESS = r'''
import json, sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[1])
import run
root = Path(sys.argv[2])
try:
    receipt = run.execute(root, [sys.executable, '-u', '-B', '-c', sys.argv[3]], root / 'execution.log')
except BaseException as error:
    print('FIXTURE_EXCEPTION ' + type(error).__name__, flush=True)
    raise SystemExit(111)
print('FIXTURE_RECEIPT ' + json.dumps(receipt), flush=True)
'''


class ChildOwnership(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='dm67-child-fixture-')
        self.addCleanup(self.temporary.cleanup)
        self.project = Path(self.temporary.name)
        self.children, self.child_pids = [], []
        self.addCleanup(self.cleanup_processes)

    def cleanup_processes(self):
        for process in self.children:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)
        for pid in self.child_pids:
            try:
                os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def launch(self, child):
        process = subprocess.Popen([sys.executable, '-u', '-B', '-c', HARNESS,
                                    str(PACKAGE), str(self.project), child],
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, start_new_session=True)
        self.children.append(process)
        return process

    def test_successful_child_has_exact_log_command_and_exit_receipt(self):
        child = 'print("CONSTRUCTED_CHILD_OUTPUT", flush=True)'
        process = self.launch(child)
        output, _ = process.communicate(timeout=8)
        self.assertEqual(process.returncode, 0, output)
        receipt = json.loads((self.project / 'execution.process.json').read_text())
        self.assertEqual(receipt['command'][-1], child)
        self.assertEqual(receipt['returncode'], 0)
        self.assertTrue(receipt['child_exit_observed'])
        self.assertEqual((self.project / 'execution.log').read_bytes(), b'CONSTRUCTED_CHILD_OUTPUT\n')

    def test_nonzero_child_preserves_command_exit_and_failure_output(self):
        child = 'import sys; print("CONSTRUCTED_FAILURE", flush=True); sys.exit(7)'
        process = self.launch(child)
        output, _ = process.communicate(timeout=8)
        self.assertEqual(process.returncode, 111, output)
        self.assertIn('FIXTURE_EXCEPTION CalledProcessError', output)
        receipt = json.loads((self.project / 'execution.process.json').read_text())
        self.assertEqual(receipt['command'][-1], child)
        self.assertEqual(receipt['returncode'], 7)
        self.assertTrue(receipt['child_exit_observed'])
        self.assertEqual((self.project / 'execution.log').read_bytes(), b'CONSTRUCTED_FAILURE\n')

    def interrupted(self, ignore_term):
        child = '''import os, signal, time
from pathlib import Path
{}Path('child.pid').write_text(str(os.getpid()))
print('CONSTRUCTED_INTERRUPT_READY', flush=True)
while True: time.sleep(.05)
'''.format('signal.signal(signal.SIGTERM, signal.SIG_IGN)\n' if ignore_term else '')
        process = self.launch(child)
        deadline = time.monotonic() + 8
        pid_path = self.project / 'child.pid'
        while not pid_path.exists() or not pid_path.read_text().strip():
            self.assertLess(time.monotonic(), deadline, 'Constructed child readiness timeout')
            self.assertIsNone(process.poll(), 'Harness exited before readiness')
            time.sleep(.02)
        pid = int(pid_path.read_text())
        self.child_pids.append(pid)
        os.kill(process.pid, signal.SIGINT)
        output, _ = process.communicate(timeout=12)
        self.assertEqual(process.returncode, 111, output)
        self.assertIn('FIXTURE_EXCEPTION KeyboardInterrupt', output)
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)
        receipt = json.loads((self.project / 'execution.process.json').read_text())
        self.assertEqual(receipt['command'][-1], child)
        self.assertEqual(receipt['returncode'], -signal.SIGKILL if ignore_term else -signal.SIGTERM)
        self.assertTrue(receipt['child_exit_observed'])

    def test_interrupt_terminates_and_reaps_cooperative_child(self):
        self.interrupted(False)

    def test_interrupt_forces_kill_and_reaps_sigterm_ignoring_child(self):
        self.interrupted(True)


def main():
    tested = ('dm67_install.py', 'dm67_common.py', 'dm67_io.py', 'run.py',
              'migration.json', 'checkpoint.json', 'evidence/cold_source_preflight.json')
    before = {name: boundary.sha(PACKAGE / name) for name in tested}
    log = io.StringIO()
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(cls)
                               for cls in (MigrationBoundary, ReturnBoundary, ChildOwnership))
    result = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    after = {name: boundary.sha(PACKAGE / name) for name in tested}
    success = result.wasSuccessful() and before == after
    report = {
        'schema': 'dancemotion.step67.handoff_boundary_tests.v1',
        'successful': success, 'tests_run': result.testsRun,
        'failures': len(result.failures), 'errors': len(result.errors),
        'tested_source_sha256': before, 'tested_source_unchanged': before == after,
        'test_program_sha256': boundary.sha(Path(__file__)),
        'actual_reference_input_count': len(FILES),
        'scope': 'Actual installer and return functions on temporary exact-byte copies of 54 authentic checkpoint inputs; injected filesystem publication/deletion/edit faults; actual standard-library short child success/failure/interrupt/forced-kill tests. The independently produced cold preflight receipt is an installation input only. No Blender or MuJoCo execution, render, visibility, physical qualification, or new scientific result is claimed.',
        'log': log.getvalue(),
    }
    print(log.getvalue(), end='')
    if ARGS.output:
        with ARGS.output.open('xb') as stream:
            stream.write(boundary.encoded(report))
        print('HANDOFF_BOUNDARY_TEST_REPORT', ARGS.output)
    else:
        print('HANDOFF_BOUNDARY_TEST_RESULT', result.testsRun, 'passed' if success else 'failed')
    return 0 if success else 1


if __name__ == '__main__':
    raise SystemExit(main())
