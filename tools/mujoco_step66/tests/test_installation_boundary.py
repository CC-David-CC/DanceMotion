"""Constructed filesystem tests of the actual Step66 source installer.

These tests use tiny, expressly artificial source/receipt files and fault
injection at publication boundaries. They do not mock a native physics pass or
pretend that a partial historical runtime is a validated project.
"""
from __future__ import annotations

from contextlib import redirect_stdout, redirect_stderr
import argparse
import hashlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock


HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--package', type=Path, default=HERE.parent if HERE.name == 'tests' else HERE.parent / 'step66_package')
parser.add_argument('--output', type=Path, help='Optional result JSON outside the immutable installed package')
ARGS, _ = parser.parse_known_args()
PACKAGE = ARGS.package.resolve()
if ARGS.output is not None:
    raw_output = ARGS.output.expanduser()
    output = raw_output.resolve()
    if raw_output.is_symlink() or output.is_relative_to(PACKAGE):
        parser.error('--output must be an ordinary path outside the immutable package')
    if output.exists():
        parser.error('--output already exists; preserve the previous test receipt')
    ARGS.output = output
sys.path.insert(0, str(PACKAGE))
import dm66_common as common
import dm66_install as installer


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def put(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)


class InstallationBoundary(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        base = Path(self.temporary.name)
        self.root, self.package = base / 'project', base / 'package'
        self.root.mkdir()
        self.package.mkdir()
        self.before = {
            'tools/mujoco_step50/whole_study.py': b'VALUE = "original source fixture"\n',
            'tools/mujoco_step50/checkpoint.json': b'{"fixture":"old checkpoint"}\n',
            'tools/mujoco_step50/SHA256SUMS.json': b'{"fixture":"old manifest"}\n',
        }
        self.after = {
            'tools/mujoco_step50/whole_study.py': b'VALUE = "migrated source fixture"\n',
            'tools/mujoco_step50/checkpoint.json': b'{"fixture":"new checkpoint"}\n',
            'tools/mujoco_step50/SHA256SUMS.json': b'{"fixture":"new manifest"}\n',
            'src/support_aware_episode.py': b'VALUE = "shared source fixture"\n',
        }
        self.dependency = 'data/immutable_fixture_receipt.json'
        self.dep_raw = b'{"fixture":true,"native_evidence":false}\n'
        for relative, raw in self.before.items():
            put(self.root / relative, raw)
        put(self.root / self.dependency, self.dep_raw)
        self.migration = {'schema': 'constructed.installation.boundary.fixture.v1', 'files': {}}
        for i, (relative, raw) in enumerate(self.after.items()):
            payload = 'payload/file_' + str(i)
            put(self.package / payload, raw)
            self.migration['files'][relative] = {
                'before': sha(self.before[relative]) if relative in self.before else None,
                'after': sha(raw), 'payload': payload,
            }
        put(self.package / 'migration.json', common.encoded(self.migration))
        checkpoint = {'files': {relative: sha(raw) for relative, raw in self.before.items()}}
        checkpoint['files'][self.dependency] = sha(self.dep_raw)
        put(self.package / 'checkpoint.json', common.encoded(checkpoint))
        self.addCleanup(mock.patch.stopall)
        mock.patch.object(common, 'HERE', self.package).start()
        mock.patch.object(installer, 'HERE', self.package).start()
        self.stdout, self.stderr = io.StringIO(), io.StringIO()

    def run_install(self):
        with redirect_stdout(self.stdout), redirect_stderr(self.stderr):
            return installer.install(self.root)

    def assert_before(self):
        for relative, raw in self.before.items():
            self.assertEqual((self.root / relative).read_bytes(), raw)
        self.assertFalse((self.root / installer.ADDED).exists())
        self.assertFalse((self.root / common.INSTALL_RECEIPT).exists())
        self.assertEqual((self.root / self.dependency).read_bytes(), self.dep_raw)

    def assert_backup(self, record):
        backup = self.root / record['backup_directory']
        for relative, raw in self.before.items():
            self.assertEqual((backup / relative).read_bytes(), raw)
        self.assertEqual(common.strict((backup / 'migration.json').read_bytes()), self.migration)

    def test_install_and_idempotent_exact_reuse_preserve_original_bytes(self):
        record = self.run_install()
        for relative, raw in self.after.items():
            self.assertEqual((self.root / relative).read_bytes(), raw)
        self.assert_backup(record)
        self.assertTrue(installer.current(self.root)[1])
        self.assertEqual(self.run_install(), record)
        self.assertEqual(len(list((self.root / 'data/source_backups').iterdir())), 1)
        self.assertFalse(record['historical_reports_rewritten'])
        self.assertEqual((self.root / self.dependency).read_bytes(), self.dep_raw)

    def test_unrecognized_local_source_edit_is_preserved_before_any_migration(self):
        path = self.root / 'tools/mujoco_step50/whole_study.py'
        edited = b'VALUE = "user edit"\n'
        path.write_bytes(edited)
        with self.assertRaisesRegex(ValueError, 'preserve the local edit'):
            self.run_install()
        self.assertEqual(path.read_bytes(), edited)
        self.assertFalse((self.root / 'data/source_backups').exists())
        self.assertFalse((self.root / common.INSTALL_RECEIPT).exists())

    def test_partial_known_source_migration_is_refused_without_filling_it_in(self):
        relative = 'tools/mujoco_step50/whole_study.py'
        (self.root / relative).write_bytes(self.after[relative])
        with self.assertRaisesRegex(ValueError, 'Partial source migration'):
            self.run_install()
        self.assertEqual((self.root / relative).read_bytes(), self.after[relative])
        self.assertFalse((self.root / installer.ADDED).exists())
        self.assertFalse((self.root / 'data/source_backups').exists())

    def test_after_bytes_without_receipt_are_not_adopted_as_an_installation(self):
        for relative, raw in self.after.items():
            put(self.root / relative, raw)
        with self.assertRaisesRegex(ValueError, 'no installation receipt'):
            self.run_install()
        self.assertFalse((self.root / 'data/source_backups').exists())

    def test_preexisting_unrelated_shared_module_is_not_replaced(self):
        foreign = b'VALUE = "independent implementation"\n'
        put(self.root / installer.ADDED, foreign)
        with self.assertRaisesRegex(ValueError, 'preserve the local edit'):
            self.run_install()
        self.assertEqual((self.root / installer.ADDED).read_bytes(), foreign)
        self.assertFalse((self.root / 'data/source_backups').exists())

    def test_payload_tamper_stops_before_project_changes(self):
        entry = next(iter(self.migration['files'].values()))
        (self.package / entry['payload']).write_bytes(b'VALUE = "tampered payload"\n')
        with self.assertRaisesRegex(ValueError, 'Migration payload changed'):
            self.run_install()
        self.assert_before()
        self.assertFalse((self.root / 'data/source_backups').exists())

    def test_prior_dependency_mismatch_stops_before_source_backup_or_changes(self):
        (self.root / self.dependency).write_bytes(b'{"changed":true}\n')
        with self.assertRaisesRegex(ValueError, 'Accepted dependency differs'):
            self.run_install()
        for relative, raw in self.before.items():
            self.assertEqual((self.root / relative).read_bytes(), raw)
        self.assertFalse((self.root / 'data/source_backups').exists())

    def test_corrupt_backup_prevents_exact_after_state_reuse(self):
        record = self.run_install()
        relative = 'tools/mujoco_step50/whole_study.py'
        backup = self.root / record['backup_directory'] / relative
        backup.write_bytes(b'VALUE = "corrupt original backup"\n')
        with self.assertRaisesRegex(ValueError, 'Original source backup differs'):
            self.run_install()
        self.assertEqual((self.root / relative).read_bytes(), self.after[relative])

    def test_mid_commit_failure_restores_owned_sources_and_keeps_backups(self):
        real = installer.atomic_publish
        failing = self.root / 'tools/mujoco_step50/checkpoint.json'
        def fail(path, raw, replace=False):
            if path == failing and raw == self.after['tools/mujoco_step50/checkpoint.json']:
                raise OSError('constructed second-source publication failure')
            return real(path, raw, replace=replace)
        with mock.patch.object(installer, 'atomic_publish', side_effect=fail):
            with self.assertRaisesRegex(OSError, 'second-source publication'):
                self.run_install()
        self.assert_before()
        folders = list((self.root / 'data/source_backups').iterdir())
        self.assertEqual(len(folders), 1)
        self.assert_backup({'backup_directory': folders[0].relative_to(self.root).as_posix()})

    def test_rollback_preserves_concurrent_edit_and_restores_other_owned_source(self):
        real = installer.atomic_publish
        edited_relative = 'tools/mujoco_step50/whole_study.py'
        edited = b'VALUE = "concurrent user edit after publication"\n'
        failing = self.root / 'tools/mujoco_step50/SHA256SUMS.json'
        def fail(path, raw, replace=False):
            if path == failing and raw == self.after['tools/mujoco_step50/SHA256SUMS.json']:
                (self.root / edited_relative).write_bytes(edited)
                raise OSError('constructed third-source publication failure')
            return real(path, raw, replace=replace)
        with mock.patch.object(installer, 'atomic_publish', side_effect=fail):
            with self.assertRaisesRegex(OSError, 'third-source publication'):
                self.run_install()
        self.assertEqual((self.root / edited_relative).read_bytes(), edited)
        for relative in self.before.keys() - {edited_relative}:
            self.assertEqual((self.root / relative).read_bytes(), self.before[relative])
        self.assertFalse((self.root / installer.ADDED).exists())
        self.assertFalse((self.root / common.INSTALL_RECEIPT).exists())
        self.assertIn('ROLLBACK_PRESERVED_CONCURRENT_EDIT', self.stderr.getvalue())

    def test_receipt_publication_failure_rolls_back_all_four_source_paths(self):
        real = installer.atomic_publish
        def fail(path, raw, replace=False):
            if path == self.root / common.INSTALL_RECEIPT:
                raise OSError('constructed receipt publication failure')
            return real(path, raw, replace=replace)
        with mock.patch.object(installer, 'atomic_publish', side_effect=fail):
            with self.assertRaisesRegex(OSError, 'receipt publication'):
                self.run_install()
        self.assert_before()

    def test_failure_after_receipt_publication_removes_owned_receipt_and_rolls_back(self):
        real = installer.current
        calls = 0
        def fail(root):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise ValueError('constructed final contract failure')
            return real(root)
        with mock.patch.object(installer, 'current', side_effect=fail):
            with self.assertRaisesRegex(ValueError, 'final contract failure'):
                self.run_install()
        self.assert_before()

    def test_source_symlink_is_refused_without_writing_through_it(self):
        relative = 'tools/mujoco_step50/whole_study.py'
        target = self.root.parent / 'outside.py'
        target.write_bytes(self.before[relative])
        path = self.root / relative
        path.unlink()
        path.symlink_to(target)
        with self.assertRaisesRegex(ValueError, 'Symlink refused'):
            self.run_install()
        self.assertEqual(target.read_bytes(), self.before[relative])
        self.assertTrue(path.is_symlink())
        self.assertFalse((self.root / 'data/source_backups').exists())


def main():
    output = io.StringIO()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(InstallationBoundary)
    result = unittest.TextTestRunner(stream=output, verbosity=2).run(suite)
    report = {
        'schema': 'dancemotion.step66.constructed_installation_boundary_tests.v1',
        'tested_source_sha256': {
            name: sha((PACKAGE / name).read_bytes())
            for name in ('dm66_common.py', 'dm66_install.py')
        },
        'test_program_sha256': sha(Path(__file__).read_bytes()),
        'tests_run': result.testsRun,
        'failures': len(result.failures),
        'errors': len(result.errors),
        'successful': result.wasSuccessful(),
        'scope': 'Actual installer functions against constructed temporary filesystem migrations; injected IO and concurrency faults are explicitly test-only. No native import, integration, historical-evidence manufacture or scientific qualification.',
        'log': output.getvalue(),
    }
    print(output.getvalue(), end='')
    if ARGS.output:
        with ARGS.output.open('xb') as stream:
            stream.write(common.encoded(report))
        print('INSTALLATION_BOUNDARY_TEST_REPORT', ARGS.output)
    else:
        print('INSTALLATION_BOUNDARY_TEST_RESULT', result.testsRun, 'tests', 'passed' if result.wasSuccessful() else 'failed')
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    raise SystemExit(main())
