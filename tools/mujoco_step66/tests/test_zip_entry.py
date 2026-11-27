"""Actual Step66 ZIP-entry filesystem boundary tests; no engine execution."""
from __future__ import annotations

from contextlib import redirect_stdout
import argparse
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import stat
import tempfile
import unittest
import warnings
from zipfile import ZipFile, ZipInfo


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
spec = importlib.util.spec_from_file_location('step66_review_zip_entry', PACKAGE / '__main__.py')
entry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(entry)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


class ZipEntryBoundary(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.project = self.base / 'project'
        self.project.mkdir()
        self.destination = self.project / 'tools/mujoco_step66'
        self.payload = {
            '__main__.py': (PACKAGE / '__main__.py').read_bytes(),
            'run.py': b'raise RuntimeError("This ZIP fixture must never execute a study")\n',
            'payload/nested_fixture.txt': b'Only a constructed installation fixture.\n',
        }
        self.sequence = 0

    def archive(self, payload=None, extra=(), manifest_mutator=None):
        payload = dict(self.payload if payload is None else payload)
        manifest = {name: sha(raw) for name, raw in payload.items()}
        if manifest_mutator:
            manifest_mutator(manifest)
        payload['SHA256SUMS.json'] = (json.dumps(manifest, indent=2) + '\n').encode()
        self.sequence += 1
        path = self.base / ('fixture_' + str(self.sequence) + '.zip')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            with ZipFile(path, 'x') as archive:
                for name, raw in payload.items():
                    archive.writestr(name, raw)
                for name, raw in extra:
                    archive.writestr(name, raw)
        return path, payload

    def install(self, archive):
        with redirect_stdout(io.StringIO()):
            return entry.install_archive(archive, self.project)

    def test_exact_install_and_reuse_preserve_every_byte(self):
        archive, payload = self.archive()
        self.assertEqual(self.install(archive), self.destination)
        before = {}
        for name, raw in payload.items():
            path = self.destination / name
            self.assertEqual(path.read_bytes(), raw)
            before[name] = path.stat().st_mtime_ns
        self.assertEqual(self.install(archive), self.destination)
        self.assertEqual(before, {name: (self.destination / name).stat().st_mtime_ns for name in payload})

    def test_bad_manifest_hash_rejected_before_installation(self):
        archive, _ = self.archive(manifest_mutator=lambda d: d.update({'run.py': '0' * 64}))
        with self.assertRaisesRegex(ValueError, 'ZIP payload hash differs'):
            self.install(archive)
        self.assertFalse(self.destination.exists())

    def test_unmanifested_member_rejected_before_installation(self):
        archive, _ = self.archive(extra=[('unmanifested.txt', b'ignored?')])
        with self.assertRaisesRegex(ValueError, 'manifest inventory differs'):
            self.install(archive)
        self.assertFalse(self.destination.exists())

    def test_unsafe_paths_rejected_before_installation(self):
        for name in ('../escape.txt', '/absolute.txt', 'a/../b.txt', './dot.txt', 'a\\b.txt'):
            with self.subTest(name=name):
                archive, _ = self.archive(extra=[(name, b'bad path')])
                with self.assertRaisesRegex(ValueError, 'Unsafe or duplicate ZIP member'):
                    self.install(archive)
                self.assertFalse(self.destination.exists())
        self.assertFalse((self.base / 'escape.txt').exists())

    def test_duplicate_member_rejected_before_installation(self):
        archive, _ = self.archive(extra=[('run.py', b'duplicate')])
        with self.assertRaisesRegex(ValueError, 'Unsafe or duplicate ZIP member'):
            self.install(archive)
        self.assertFalse(self.destination.exists())

    def test_archive_symlink_rejected_before_installation(self):
        link = ZipInfo('link')
        link.create_system = 3
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        archive, _ = self.archive(extra=[(link, b'../../outside')])
        with self.assertRaisesRegex(ValueError, 'Unsafe or duplicate ZIP member'):
            self.install(archive)
        self.assertFalse(self.destination.exists())

    def test_existing_different_package_is_preserved(self):
        archive, _ = self.archive()
        self.install(archive)
        changed = self.destination / 'run.py'
        changed.write_bytes(b'LOCAL_CHANGE = True\n')
        with self.assertRaisesRegex(ValueError, 'Existing Step66 installation differs'):
            self.install(archive)
        self.assertEqual(changed.read_bytes(), b'LOCAL_CHANGE = True\n')

    def test_existing_additional_file_is_not_deleted_or_adopted(self):
        archive, _ = self.archive()
        self.install(archive)
        extra = self.destination / 'my_notes.txt'
        extra.write_bytes(b'preserve this local artifact')
        with self.assertRaisesRegex(ValueError, 'Existing Step66 installation differs'):
            self.install(archive)
        self.assertEqual(extra.read_bytes(), b'preserve this local artifact')

    def test_existing_package_symlink_is_refused(self):
        archive, _ = self.archive()
        self.destination.parent.mkdir()
        outside = self.base / 'outside'
        outside.mkdir()
        self.destination.symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'Symlink installation path refused'):
            self.install(archive)
        self.assertEqual(list(outside.iterdir()), [])

    def test_existing_nested_symlink_is_refused(self):
        archive, _ = self.archive()
        self.install(archive)
        target = self.destination / 'payload/nested_fixture.txt'
        outside = self.base / 'outside.txt'
        outside.write_bytes(target.read_bytes())
        target.unlink()
        target.symlink_to(outside)
        with self.assertRaisesRegex(ValueError, 'Installed package contains a symlink'):
            self.install(archive)
        self.assertTrue(target.is_symlink())


def main():
    output = io.StringIO()
    result = unittest.TextTestRunner(stream=output, verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(ZipEntryBoundary))
    report = {
        'schema': 'dancemotion.step66.constructed_zip_entry_tests.v1',
        'entry_source_sha256': sha((PACKAGE / '__main__.py').read_bytes()),
        'test_program_sha256': sha(Path(__file__).read_bytes()),
        'tests_run': result.testsRun, 'failures': len(result.failures), 'errors': len(result.errors),
        'successful': result.wasSuccessful(),
        'scope': 'Actual install_archive entrypoint against constructed ZIP/filesystem boundaries. No runner, native engine, source migration or simulation was executed.',
        'log': output.getvalue(),
    }
    print(output.getvalue(), end='')
    if ARGS.output:
        with ARGS.output.open('x') as stream:
            stream.write(json.dumps(report, indent=2) + '\n')
        print('ZIP_ENTRY_TEST_REPORT', ARGS.output)
    else:
        print('ZIP_ENTRY_TEST_RESULT', result.testsRun, 'tests', 'passed' if result.wasSuccessful() else 'failed')
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    raise SystemExit(main())
