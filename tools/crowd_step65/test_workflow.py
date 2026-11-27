"""Boundary tests for the new experiment; no native execution is simulated."""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import dm65_common as c
import run as runner


class InputBoundaryTests(unittest.TestCase):
    def test_changed_runtime_is_rejected_before_any_scientific_import(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            p = root / 'src/should_not_import.py'
            p.parent.mkdir()
            p.write_text('raise RuntimeError("This must not execute")\n')
            checkpoint = {'files': {'src/should_not_import.py': '0' * 64},
                          'modules': {'should_not_import': 'src/should_not_import.py'}}
            with patch.object(c, 'checkpoint', return_value=checkpoint), \
                 patch.object(c.importlib, 'import_module') as imported:
                with self.assertRaisesRegex(ValueError, 'Input changed'):
                    c.bind_modules(root)
                imported.assert_not_called()

    def test_added_camera_request_requires_real_fixed_baseline_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for rel in (c.SOURCE, c.INSPECTION):
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b'{}\n')
            with self.assertRaisesRegex(ValueError, 'Missing ordinary file'):
                c.camera_request(root)
            baseline = root / c.FIXED_ANNOTATION
            baseline.parent.mkdir(parents=True)
            baseline.write_bytes(b'{"actual": "fixed-baseline"}\n')
            request = c.camera_request(root)
            self.assertEqual(request['baseline_annotations_sha256'], hashlib.sha256(baseline.read_bytes()).hexdigest())
            self.assertEqual(request['schema'], 'dancemotion.capture_camera_request.v2')
            self.assertEqual(request['framing_requirements'], {})
            self.assertEqual(request['camera_order'], [c.CAMERA])
            self.assertEqual(request['added_cameras'], [c.design()['moving_camera']])
            self.assertNotIn('camera_samples', request)

    def test_prior_and_partial_output_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / c.WORK
            output.mkdir(parents=True)
            evidence = output / 'partial_native_evidence.json'
            evidence.write_bytes(b'{"status":"interrupted"}\n')
            before = evidence.read_bytes()
            with self.assertRaisesRegex(ValueError, 'already exists'):
                c.guard_outputs(root)
            self.assertEqual(evidence.read_bytes(), before)

    def test_output_symlink_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'data').mkdir()
            (root / c.WORK).symlink_to(root / 'not-created')
            with self.assertRaisesRegex(ValueError, 'Symlink refused'):
                c.guard_outputs(root)
            self.assertFalse((root / 'not-created').exists())

    def test_missing_native_file_stops_before_output_or_subprocess(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            here = root / c.PACKAGE
            here.mkdir(parents=True)
            cp = {'files': {}, 'native_file': {'path': c.BLEND, 'sha256': '0' * 64}}
            output = io.StringIO()
            with patch.object(runner, 'HERE', here), \
                 patch.object(runner, 'checkpoint', return_value=cp), \
                 patch.object(c, 'checkpoint', return_value=cp), \
                 patch.object(runner, 'package_check', return_value={}), \
                 patch.object(runner.subprocess, 'run') as called, \
                 redirect_stdout(output), redirect_stderr(output):
                self.assertEqual(runner.run(root), 1)
                called.assert_not_called()
            self.assertIn('STEP65_PREFLIGHT_FAILED', output.getvalue())
            self.assertFalse((root / c.WORK).exists())
            self.assertFalse((root / c.RETURN).exists())

    def test_return_archive_preserves_failed_bytes_and_hashes(self):
        from zipfile import ZipFile
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'data').mkdir()
            (root / 'data/failure.json').write_bytes(b'{"status":"FAILED"}\n')
            returned = c.create_return(root, 'data/return.zip', {'data/failure.json'},
                                       prior_files={}, scope='Unit-test failure evidence only; no native execution.')
            with ZipFile(returned) as archive:
                manifest = json.loads(archive.read('return_manifest.json'))
                self.assertEqual(manifest['schema'], 'dancemotion.step65.return.v1')
                self.assertEqual(archive.read('data/failure.json'), (root / 'data/failure.json').read_bytes())
                self.assertEqual(manifest['files']['data/failure.json'], c.sha(root / 'data/failure.json'))
            before = returned.read_bytes()
            with self.assertRaises(FileExistsError):
                c.create_return(root, 'data/return.zip', {'data/failure.json'}, prior_files={}, scope='Do not overwrite')
            self.assertEqual(returned.read_bytes(), before)


if __name__ == '__main__':
    unittest.main()
