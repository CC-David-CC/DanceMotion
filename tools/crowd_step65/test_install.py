"""The executable ZIP reaches the runner only after exact create-or-reuse checks."""
from __future__ import annotations

from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

spec = importlib.util.spec_from_file_location('step65_zip_entry', Path(__file__).with_name('__main__.py'))
bootstrap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bootstrap)


def package(path, extra=None, corrupt=False):
    files = {'__main__.py': b'# constructed install fixture\n', 'run.py': b'# never executed by these tests\n',
             'evidence/proof.json': b'{"fixture":true}\n'}
    files.update(extra or {})
    manifest = {name: hashlib.sha256(raw).hexdigest() for name, raw in files.items()}
    if corrupt:
        manifest['run.py'] = '0' * 64
    with ZipFile(path, 'x') as archive:
        for name, raw in files.items():
            archive.writestr(name, raw)
        archive.writestr('SHA256SUMS.json', json.dumps(manifest))
    return files


class ZipInstallationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.archive = self.root / 'fixture.zip'
        self.project = self.root / 'project'
        self.project.mkdir()

    def install(self):
        with redirect_stdout(io.StringIO()):
            return bootstrap.install_archive(self.archive, self.project)

    def test_exact_bytes_install_and_reuse_without_replacing_files(self):
        files = package(self.archive)
        destination = self.install()
        stat_before = {name: (destination / name).stat().st_mtime_ns for name in files}
        self.assertEqual(self.install(), destination)
        for name, raw in files.items():
            self.assertEqual((destination / name).read_bytes(), raw)
            self.assertEqual((destination / name).stat().st_mtime_ns, stat_before[name])
        self.assertFalse((self.project / 'data').exists())

    def test_changed_installation_is_preserved_and_refused(self):
        package(self.archive)
        destination = self.install()
        (destination / 'run.py').write_bytes(b'preserve this changed file')
        with self.assertRaisesRegex(ValueError, 'differs'):
            self.install()
        self.assertEqual((destination / 'run.py').read_bytes(), b'preserve this changed file')

    def test_hash_failure_creates_no_installation(self):
        package(self.archive, corrupt=True)
        with self.assertRaisesRegex(ValueError, 'hash differs'):
            self.install()
        self.assertFalse((self.project / 'tools').exists())

    def test_member_traversal_is_refused_before_writing(self):
        package(self.archive, {'../escaped': b'forbidden'})
        with self.assertRaisesRegex(ValueError, 'Unsafe'):
            self.install()
        self.assertFalse((self.project / 'tools').exists())
        self.assertFalse((self.root / 'escaped').exists())

    def test_symlink_installation_parent_is_refused(self):
        package(self.archive)
        unrelated = self.root / 'unrelated'
        unrelated.mkdir()
        (self.project / 'tools').symlink_to(unrelated, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'Symlink'):
            self.install()
        self.assertEqual(list(unrelated.iterdir()), [])


if __name__ == '__main__':
    unittest.main()
