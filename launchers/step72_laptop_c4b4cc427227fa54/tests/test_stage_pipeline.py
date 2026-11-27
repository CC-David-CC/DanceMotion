"""Controlled orchestration tests; no native rendering, CUDA, or training.

Real file publication, handoff hashing, relocation checks, stage control flow,
process-log binding, and full archive creation/verification are exercised.
Scientific producer/learner functions are explicit deterministic fixtures.
"""
from __future__ import annotations

import builtins
import atexit
from contextlib import ExitStack
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
from zipfile import ZipFile

BASE = Path(__file__).resolve().parents[1]
SCIENTIFIC = BASE / 'scientific'
if not SCIENTIFIC.is_dir():
    _scientific_temporary = tempfile.TemporaryDirectory(prefix='step72-test-source-')
    atexit.register(_scientific_temporary.cleanup)
    SCIENTIFIC = Path(_scientific_temporary.name)
    with ZipFile(BASE / 'Step72-Scientific-Stages.zip') as package:
        package.extractall(SCIENTIFIC)
sys.path.insert(0, str(SCIENTIFIC))
spec = importlib.util.spec_from_file_location('step72_stage_driver_under_test', SCIENTIFIC / 'run.py')
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)
import dm72_capture
from dm72_io import REQUIRED, encoded, publish, read, sha
from archive_run import verify_archive

BINARY = '/unavailable/capture-host/usr/bin/blender'
BINARY_SHA = 'd' * 64


class StagePipeline(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root = self.base / 'capture_host' / 'run'
        self.root.mkdir(parents=True)
        for name in REQUIRED:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('fixture only\n')
        (self.root / 'selection.json').write_bytes(encoded({'fixture': 'frozen selection'}))
        (self.root / 'experiment.json').write_bytes(encoded({
            'selection_file_sha256': sha(self.root / 'selection.json')}))
        # These are immutable fixture inputs, not a representation of real data.
        manifest = {p.relative_to(self.root).as_posix(): sha(p)
                    for p in self.root.rglob('*') if p.is_file()}
        publish(self.root / 'SHA256SUMS.json', manifest)
        self.calls = []

    def fake_resolver(self, argument, cache, evidence):
        self.assertEqual(argument, BINARY)
        publish(evidence / 'blender_runtime.json', {
            'schema': 'dancemotion.step72.blender_runtime.v1', 'succeeded': True,
            'selected': {'exact_version': True, 'executable': BINARY,
                         'executable_sha256': BINARY_SHA}})
        return Path(BINARY)

    def process(self, root, command, log):
        self.calls.append(list(command))
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_bytes(b'controlled process fixture\n')
        receipt = {'schema': 'dancemotion.step72.process.v1', 'succeeded': True,
                   'returncode': 0, 'process_started': True, 'child_exit_observed': True,
                   'pid': len(self.calls) + 100, 'cwd': str(root), 'command': list(command),
                   'log': log.relative_to(root).as_posix(), 'log_sha256': sha(log),
                   'log_bytes': log.stat().st_size}
        publish(log.with_suffix('.receipt.json'), receipt)
        if '--output' in command:
            target = Path(command[command.index('--output') + 1])
            target.mkdir(exist_ok=False)
            publish(target / 'report.json', {
                'schema': 'dancemotion.step72.native_render_runtime.v1',
                'succeeded': True, 'render_completed': True, 'blender_version': '5.0.1',
                'require_accelerated': '--require-accelerated' in command,
                'hardware_graphics_established': True})
        elif any(str(x).endswith('dm72_verify.py') for x in command):
            publish(root / 'results/verification.json', {
                'status': 'STEP72_FINAL_COMPARISON_VERIFIED', 'execution_complete': True,
                'comparisons': {'fixture': True}})
        return receipt

    @staticmethod
    def proof(case, partition):
        return {'case': case, 'partition': partition, 'native_runtime': {
            'blender_binary_path': BINARY, 'blender_binary_sha256': BINARY_SHA}}

    def fake_capture(self, root, blender, execute):
        self.assertEqual(str(blender), BINARY)
        folder = root / 'results/capture'
        folder.mkdir()
        report = {'schema': 'dancemotion.step72.capture.v1',
                  'status': 'STEP72_FIVE_CAMERA_COVERAGE_CAPTURE_VERIFIED', 'images': 480,
                  'captures': [self.proof(c, p) for c in dm72_capture.CASES for p in dm72_capture.PARTITIONS],
                  'selection_sha256': sha(root / 'selection.json'),
                  'capture_and_verification_blender_sha256': BINARY_SHA,
                  'learner_executed': False, 'commands': []}
        publish(folder / 'report.json', report)
        return report

    def patches(self, root, *, environment=None):
        stack = ExitStack()
        stack.enter_context(patch.object(driver, '__file__', str(root / 'run.py')))
        stack.enter_context(patch.object(driver, 'resolve_blender', self.fake_resolver))
        stack.enter_context(patch.object(driver, 'execute', self.process))
        stack.enter_context(patch.object(dm72_capture, 'capture', self.fake_capture))
        stack.enter_context(patch.object(dm72_capture, 'load_capture',
                                         lambda r, c, p: ({}, {}, self.proof(c, p))))
        selection = types.ModuleType('dm72_selection')
        selection.verify_selection = lambda p, s: {'fixture': 'selection verified'}
        stack.enter_context(patch.dict(sys.modules, {'dm72_selection': selection}))
        if environment is not None:
            stack.enter_context(patch.object(driver, 'environment', environment))
        return stack

    def capture(self):
        def forbidden_environment(device):
            raise AssertionError('capture-only called numerical environment')
        original_import = builtins.__import__
        def guarded_import(name, *args, **kwargs):
            if name.split('.')[0] in ('torch', 'numpy', 'PIL'):
                raise AssertionError('capture-only imported numerical dependency: ' + name)
            return original_import(name, *args, **kwargs)
        with self.patches(self.root, environment=forbidden_environment), patch('builtins.__import__', guarded_import):
            self.assertEqual(driver.run('cuda:0', BINARY, stage='capture'), 0)
        return read(self.root, driver.READY)

    def learning_fixtures(self):
        dataset = types.ModuleType('dm72_dataset')
        dataset.build_dataset = lambda r: publish(r / 'dataset.json', {'fixture': 'assembled on learner'})
        learning = types.ModuleType('dm72_learning')
        learning.bind_reference = lambda r: object()
        learning.validate_dataset = lambda r, ref: object()
        def schedule(root, data):
            target = root / 'results/schedule.json'
            publish(target, {'fixture': 'schedule frozen'})
            return {}, sha(target)
        learning.freeze_schedule = schedule
        review = types.ModuleType('dm72_review')
        def write_review(root):
            target = root / 'results/index.html'
            publish(target, b'<p>controlled review fixture</p>\n')
            return target
        review.write_review = write_review
        return patch.dict(sys.modules, {'dm72_dataset': dataset, 'dm72_learning': learning,
                                        'dm72_review': review})

    def relocate(self):
        remote = self.base / 'learning_host' / 'different_run_name'
        shutil.copytree(self.root, remote)
        return remote

    def test_capture_requires_graphics_without_importing_torch_and_commits_no_learning(self):
        ready = self.capture()
        self.assertEqual(ready['status'], 'STEP72_CAPTURE_READY')
        self.assertEqual(ready['intended_learning_device'], 'cuda:0')
        self.assertEqual(ready['capture_host']['run_root'], str(self.root))
        self.assertIn('--require-accelerated', self.calls[0])
        self.assertFalse((self.root / 'dataset.json').exists())
        self.assertFalse((self.root / 'results/environment.json').exists())
        self.assertFalse((self.root / 'results/learning_started.json').exists())
        self.assertEqual(set(ready['payload_files_sha256']),
                         {p.relative_to(self.root).as_posix() for p in self.root.rglob('*')
                          if p.is_file()} - {driver.READY})

    def test_relocated_handoff_runs_shared_learning_tail_and_returns_verified_full_archive(self):
        ready = self.capture()
        ready_sha = sha(self.root / driver.READY)
        remote = self.relocate()
        with self.patches(remote, environment=lambda d: {'fixture': 'CUDA learning host', 'requested_device': d}), \
                self.learning_fixtures(), patch.object(driver, 'capture_stage', side_effect=AssertionError('learner rerendered')):
            self.assertEqual(driver.run('cuda:0', None, stage='learn'), 0)
        report = read(remote, 'results/run_report.json')
        self.assertEqual(report['capture_host']['run_root'], str(self.root))
        self.assertEqual(report['learning_host']['run_root'], str(remote))
        self.assertEqual(report['capture_ready_sha256'], ready_sha)
        self.assertEqual(sha(remote / driver.READY), ready_sha)
        self.assertTrue(report['all_capture_handoff_files_unchanged'])
        training = [c for c in self.calls if '--branch' in c]
        self.assertEqual([c[c.index('--branch') + 1] for c in training], ['narrow', 'broad'])
        self.assertEqual(len([c for c in self.calls if any(x.endswith('dm72_verify.py') for x in c)]), 1)
        archive = remote.parent / (remote.name + '_full.zip')
        receipt = verify_archive(archive)
        self.assertEqual(receipt['status'], 'FULL_RUN_ARCHIVE_VERIFIED')
        self.assertEqual(receipt['sha256'], Path(str(archive) + '.sha256').read_text().split()[0])
        self.assertEqual(read(remote, driver.READY), ready)

    def test_modified_capture_payload_blocks_learning_and_archives_failure(self):
        self.capture()
        remote = self.relocate()
        (remote / 'results/runtime/render_probe.log').write_bytes(b'altered proof\n')
        with self.patches(remote), patch.object(driver, 'learning_stage', side_effect=AssertionError('invalid handoff learned')):
            with self.assertRaisesRegex(ValueError, 'Frozen capture payload changed'):
                driver.run('cuda:0', None, stage='learn')
        self.assertFalse((remote / 'results/learning_started.json').exists())
        self.assertEqual(read(remote, 'results/failure.json')['active_stage'], 'capture_handoff_validation')
        receipt = verify_archive(remote.parent / (remote.name + '_failure_full.zip'))
        self.assertEqual(receipt['status'], 'FULL_RUN_ARCHIVE_VERIFIED')

    def test_graphics_failure_is_capture_failure_without_learning_dependencies(self):
        def failed_process(root, command, log):
            raise RuntimeError('fixture graphics acceleration unavailable')
        with self.patches(self.root, environment=lambda d: self.fail('capture called CUDA')), \
                patch.object(driver, 'execute', failed_process):
            with self.assertRaisesRegex(RuntimeError, 'graphics acceleration unavailable'):
                driver.run('cuda:0', BINARY, stage='capture')
        self.assertFalse((self.root / driver.READY).exists())
        self.assertFalse((self.root / 'dataset.json').exists())
        self.assertEqual(verify_archive(self.root.parent / (self.root.name + '_failure_full.zip'))['status'],
                         'FULL_RUN_ARCHIVE_VERIFIED')

    def test_learning_environment_failure_preserves_capture_and_archives_evidence(self):
        self.capture()
        remote = self.relocate()
        def failed_environment(device):
            raise RuntimeError('fixture CUDA unavailable')
        with self.patches(remote, environment=failed_environment):
            with self.assertRaisesRegex(RuntimeError, 'CUDA unavailable'):
                driver.run('cuda:0', None, stage='learn')
        self.assertTrue((remote / 'results/learning_started.json').exists())
        self.assertFalse((remote / 'dataset.json').exists())
        self.assertEqual(read(remote, 'results/failure.json')['active_stage'], 'learning_environment')
        self.assertEqual(verify_archive(remote.parent / (remote.name + '_failure_full.zip'))['status'],
                         'FULL_RUN_ARCHIVE_VERIFIED')

    def test_extra_output_or_existing_dataset_is_not_resumed(self):
        self.capture()
        remote = self.relocate()
        (remote / 'dataset.json').write_bytes(b'{}')
        before = {p.relative_to(remote).as_posix(): sha(p) for p in remote.rglob('*') if p.is_file()}
        with self.patches(remote):
            with self.assertRaisesRegex(ValueError, 'Learning outputs already exist'):
                driver.run('cuda:0', None, stage='learn')
        self.assertEqual(before, {p.relative_to(remote).as_posix(): sha(p)
                                  for p in remote.rglob('*') if p.is_file()})

    def test_old_run_signature_keeps_single_shared_learning_tail(self):
        environments = []
        def env(device):
            environments.append(device)
            return {'fixture': 'combined runtime', 'requested_device': device}
        with self.patches(self.root, environment=env), self.learning_fixtures():
            self.assertEqual(driver.run('cuda:0', BINARY), 0)
        self.assertEqual(environments, ['cuda:0'])
        self.assertEqual(read(self.root, 'results/run_report.json')['status'],
                         'STEP72_COVERAGE_COMPARISON_COMPLETE')
        self.assertEqual(len([c for c in self.calls if '--branch' in c]), 2)


if __name__ == '__main__':
    unittest.main(verbosity=2)
