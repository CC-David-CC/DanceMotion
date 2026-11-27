"""Real failure/cancellation regressions; no native execution or physical claims."""
from contextlib import redirect_stdout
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
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import dm64_io as boundary
import dm64_common as common

HERE = Path(__file__).resolve().parent


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.root = self.base / 'project'
        for directory in ('data', 'renders', 'scenes'):
            (self.root / directory).mkdir(parents=True)

    def fixture(self, changed):
        target = self.root / 'tools/attribution_step64'
        target.mkdir(parents=True)
        for name in ('run.py', 'dm64_common.py', 'dm64_io.py', 'dm64_verify.py',
                     'dm64_native.py', 'dm64_catalog.py', 'dm64_review.py', 'design.json'):
            shutil.copyfile(HERE / name, target / name)
        source = self.root / 'data/accepted.json'
        source.write_bytes(b'{"accepted":true}\n')
        cp = {'files': {'data/accepted.json': boundary.sha(source)}, 'modules': {}}
        (target / 'checkpoint.json').write_bytes(boundary.encoded(cp))
        manifest = {p.name: boundary.sha(p) for p in target.iterdir()}
        (target / 'SHA256SUMS.json').write_bytes(boundary.encoded(manifest))
        if changed:
            source.write_bytes(b'{"changed":true}\n')
        empty = self.base / 'empty-path'
        empty.mkdir()
        env = dict(os.environ, PATH=str(empty), PYTHONDONTWRITEBYTECODE='1')
        command = [sys.executable, '-B', str(target / 'run.py'), '--project', str(self.root)]
        result = subprocess.run(command, cwd=self.root, env=env, capture_output=True, text=True, timeout=30)
        return result, command, env, cp

    def failure(self, result, cp):
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn('STEP64_FAILED_RETURN_PACKAGE_CREATED', result.stdout)
        self.assertNotIn(common.STATUS, result.stdout)
        archive = self.root / common.FAILURE_RETURN
        with ZipFile(archive) as bundle:
            self.assertIsNone(bundle.testzip())
            manifest = json.loads(bundle.read('return_manifest.json'))
            self.assertEqual(manifest['schema'], 'dancemotion.step64.return.v1')
            self.assertEqual(set(bundle.namelist()), set(manifest['files']) | {'return_manifest.json'})
            for name, h in manifest['files'].items():
                self.assertEqual(hashlib.sha256(bundle.read(name)).hexdigest(), h)
            failure = json.loads(bundle.read(common.WORK + '/failure.json'))
        self.assertEqual(manifest['prior_files_referenced_not_duplicated'], cp['files'])
        self.assertEqual(failure['commands_completed'], [])
        self.assertFalse(failure['automatic_retry'])
        self.assertFalse((self.root / common.RETURN).exists())
        self.assertEqual(list((self.root / 'scenes').iterdir()), [])
        return failure

    def test_changed_checkpoint_returns_diagnostics_and_retry_preserves_them(self):
        result, command, env, cp = self.fixture(changed=True)
        self.assertIn('Input changed', self.failure(result, cp)['error'])
        self.assertEqual((self.root / 'data/accepted.json').read_bytes(), b'{"changed":true}\n')
        before = boundary.sha(self.root / common.FAILURE_RETURN)
        again = subprocess.run(command, cwd=self.root, env=env, capture_output=True, text=True, timeout=30)
        self.assertNotEqual(again.returncode, 0)
        self.assertIn('output already exists', again.stderr)
        self.assertEqual(boundary.sha(self.root / common.FAILURE_RETURN), before)

    def test_missing_blender_returns_evidence_without_installing(self):
        result, _, _, cp = self.fixture(changed=False)
        self.assertIn('Blender is not on PATH', self.failure(result, cp)['error'])
        self.assertEqual((self.root / 'data/accepted.json').read_bytes(), b'{"accepted":true}\n')

    def test_existing_scene_and_symlink_parent_are_preserved(self):
        scene = self.root / common.BLEND
        scene.write_bytes(b'accepted or partial native scene')
        with self.assertRaisesRegex(ValueError, 'already exists'):
            common.guard_outputs(self.root)
        self.assertEqual(scene.read_bytes(), b'accepted or partial native scene')
        scene.unlink()
        (self.root / 'scenes').rmdir()
        outside = self.base / 'outside'
        outside.mkdir()
        (self.root / 'scenes').symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'Symlink refused'):
            common.guard_outputs(self.root)
        self.assertEqual(list(outside.iterdir()), [])

    def test_real_command_logs_success_and_failure(self):
        good = self.root / 'data/good.log'
        with redirect_stdout(io.StringIO()):
            receipt = boundary.execute(self.root, [sys.executable, '-B', '-c', "print('constructed test')"], good)
        self.assertEqual(receipt['returncode'], 0)
        self.assertEqual(receipt['log_sha256'], boundary.sha(good))
        bad = self.root / 'data/bad.log'
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, 'code 7'):
            boundary.execute(self.root, [sys.executable, '-B', '-c',
                "import sys; print('partial diagnostic'); sys.exit(7)"], bad)
        self.assertEqual(bad.read_bytes(), b'partial diagnostic\n')

    @unittest.skipUnless(os.name == 'posix', 'POSIX child-process ownership')
    def test_interrupt_reaps_own_child_before_failure_packaging(self):
        children = []
        log = self.root / 'data/cancelled.log'
        def interrupt(message, *args, **kwargs):
            if str(message).startswith('CHILD_PID='):
                children.append(int(str(message).strip().split('=', 1)[1]))
                raise KeyboardInterrupt
        try:
            with patch.object(boundary, 'print', interrupt, create=True), self.assertRaises(KeyboardInterrupt):
                boundary.execute(self.root, [sys.executable, '-B', '-c',
                    "import os,time; print('CHILD_PID='+str(os.getpid()),flush=True); time.sleep(30)"], log)
            self.assertEqual(len(children), 1)
            self.assertEqual(log.read_bytes(), ('CHILD_PID=' + str(children[0]) + '\n').encode())
            with self.assertRaises(ProcessLookupError):
                os.kill(children[0], 0)
        finally:
            for pid in children:
                try:
                    waited, _ = os.waitpid(pid, os.WNOHANG)
                except ChildProcessError:
                    continue
                if waited == 0:
                    os.kill(pid, signal.SIGKILL)
                    os.waitpid(pid, 0)

    def test_create_only_publish_and_return_archive(self):
        path = self.root / 'data/value.json'
        boundary.publish(path, {'value': 'original'})
        with self.assertRaises(FileExistsError):
            boundary.publish(path, {'value': 'replacement'})
        target = boundary.create_return(self.root, 'data/test_return.zip', ['data/value.json'],
                                         prior_files={}, scope='Constructed boundary test')
        before = target.read_bytes()
        with self.assertRaises(FileExistsError):
            boundary.create_return(self.root, 'data/test_return.zip', ['data/value.json'], prior_files={}, scope='Test')
        self.assertEqual(target.read_bytes(), before)
        self.assertEqual(boundary.read(self.root, 'data/value.json'), {'value': 'original'})


if __name__ == '__main__':
    unittest.main()
