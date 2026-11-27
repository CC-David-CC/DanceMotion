"""Controlled subprocess and archive tests; no SSH, Blender, CUDA, or training.

The fake scientific stage only writes tiny fixture reports and creates archives
using the actual complete-run archiver. Controller detachment, copy integrity,
at-most-once start, and success/failure classification execute for real.
"""
from __future__ import annotations

import importlib.util
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
spec = importlib.util.spec_from_file_location('step72_remote_under_test', BASE / 'remote_job.py')
job = importlib.util.module_from_spec(spec)
spec.loader.exec_module(job)
from archive_run import create_archive, verify_archive

FIXTURE_DRIVER = r'''import argparse,json,os,signal,time
from pathlib import Path
from archive_run import create_archive
p=argparse.ArgumentParser();p.add_argument('--stage');p.add_argument('--device');a=p.parse_args()
assert a.stage=='learn' and a.device=='cuda:0'
root=Path(__file__).parent
behavior=json.loads((root/'fixture.json').read_text())
with (root/'results/calls.txt').open('a') as f:f.write('controlled fake learning call\n')
print('CONTROLLED_FIXTURE_LEARNING_STARTED',flush=True)
time.sleep(behavior['delay'])
if behavior['mode']=='crash':raise SystemExit(9)
if behavior['mode']=='signal':os.kill(os.getpid(),signal.SIGKILL)
failed=behavior['mode']=='failed'
if failed:
 (root/'results/failure.json').write_text(json.dumps({'status':'STEP72_FAILED','fixture':True}))
else:
 (root/'results/run_report.json').write_text(json.dumps({'status':'STEP72_COVERAGE_COMPARISON_COMPLETE','execution_complete':True,'fixture':True}))
suffix='_failure_full.zip' if failed else '_full.zip'
archive=root.parent/(root.name+suffix)
receipt=create_archive(root,archive)
Path(str(archive)+'.sha256').write_text(receipt['sha256']+'  '+archive.name+'\n')
print('CONTROLLED_FIXTURE_ARCHIVE_CREATED',flush=True)
raise SystemExit(1 if failed else 0)
'''


class RemoteJob(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.stage = self.base / 'remote' / 'step72_fixture'
        self.stage.mkdir(parents=True)
        self.root = self.base / 'capture_host' / self.stage.name
        self.root.mkdir(parents=True)
        (self.root / 'results').mkdir()
        (self.root / 'run.py').write_text(FIXTURE_DRIVER)
        (self.root / 'dm72_io.py').write_text('# Explicit fixture: not the scientific implementation.\n')
        shutil.copyfile(BASE / 'archive_run.py', self.root / 'archive_run.py')

    def fixture(self, mode='complete', delay=.15):
        (self.root / 'fixture.json').write_text(json.dumps({'mode': mode, 'delay': delay}))
        # Historical paths remain evidence and need not exist on the learner.
        ready = {'status': 'STEP72_CAPTURE_READY', 'fixture': True,
                 'binary': '/capture-host/usr/bin/blender', 'nominal_local_path': '/usr/bin/5.0'}
        (self.root / 'results/capture_ready.json').write_text(json.dumps(ready))
        immutable = {p.name: job.sha(p) for p in self.root.iterdir() if p.is_file()}
        (self.root / 'SHA256SUMS.json').write_text(json.dumps(immutable))
        receipt = create_archive(self.root, self.stage / 'capture_full.zip')
        transfer = {'session_id': self.stage.name, 'run_basename': self.root.name,
                    'capture_sha256': receipt['sha256'],
                    'scientific_manifest_sha256': job.sha(self.root / 'SHA256SUMS.json'),
                    'capture_ready_sha256': job.sha(self.root / 'results/capture_ready.json')}
        job.publish(self.stage / 'transfer.json', transfer)
        self.transfer = transfer
        return transfer

    def prepare(self, mode='complete', delay=.15):
        self.fixture(mode, delay)
        result = job.prepare(self.stage, self.transfer['capture_sha256'], python=Path(sys.executable))
        self.remote_root = Path(result['run'])
        return result

    def wait_terminal(self):
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            result = job.status(self.stage)
            if result['terminal']:
                # Our test process directly owns a supervisor when start() was
                # called in-process; reap it without changing job semantics.
                spawn = job.read_json(self.stage / 'spawn.json').get('process')
                if spawn:
                    try:
                        os.waitpid(spawn['pid'], os.WNOHANG)
                    except ChildProcessError:
                        pass
                return result
            time.sleep(.04)
        self.fail('Controlled remote supervisor did not finish: ' + repr(job.status(self.stage)))

    def test_verified_capture_is_atomically_published_and_reprepare_is_idempotent(self):
        first = self.prepare()
        self.assertFalse((self.stage / 'run.preparing').exists())
        self.assertTrue(self.remote_root.is_dir())
        self.assertEqual(job.read_json(self.stage / 'run/prepared.json'), first)
        self.assertEqual((self.remote_root / 'results/capture_ready.json').read_bytes(),
                         (self.root / 'results/capture_ready.json').read_bytes())
        self.assertEqual(job.prepare(self.stage, self.transfer['capture_sha256']), first)
        self.assertEqual({p.relative_to(self.root) for p in self.root.rglob('*')},
                         {p.relative_to(self.remote_root) for p in self.remote_root.rglob('*')})

    def test_handoff_digest_mismatch_preserves_partial_extraction_without_publishing(self):
        self.fixture()
        value = {**self.transfer, 'capture_ready_sha256': 'f' * 64}
        job.publish(self.stage / 'transfer.json', value, replace=True)
        with self.assertRaisesRegex(RuntimeError, 'capture completion receipt'):
            job.prepare(self.stage, value['capture_sha256'], python=Path(sys.executable))
        self.assertTrue((self.stage / 'run.preparing').is_dir())
        self.assertFalse((self.stage / 'run').exists())
        self.assertFalse((self.stage / 'run/prepared.json').exists())

    def test_wrong_outer_hash_is_refused_before_extraction(self):
        self.fixture()
        value = {**self.transfer, 'capture_sha256': 'f' * 64}
        job.publish(self.stage / 'transfer.json', value, replace=True)
        with self.assertRaisesRegex(RuntimeError, 'full capture archive'):
            job.prepare(self.stage, value['capture_sha256'], python=Path(sys.executable))
        self.assertFalse((self.stage / 'run.preparing').exists())

    def test_prior_partial_extraction_is_not_overwritten(self):
        self.fixture()
        partial = self.stage / 'run.preparing'
        partial.mkdir()
        (partial / 'keep.txt').write_text('preserve this failed attempt')
        with self.assertRaisesRegex(RuntimeError, 'existing remote extraction'):
            job.prepare(self.stage, self.transfer['capture_sha256'], python=Path(sys.executable))
        self.assertEqual((partial / 'keep.txt').read_text(), 'preserve this failed attempt')

    def test_interrupted_commit_exposes_neither_run_nor_prepared_state(self):
        self.fixture()
        with patch.object(job.os, 'rename', side_effect=OSError('controlled interruption at directory commit')):
            with self.assertRaisesRegex(OSError, 'controlled interruption'):
                job.prepare(self.stage, self.transfer['capture_sha256'], python=Path(sys.executable))
        self.assertFalse((self.stage / 'run').exists())
        self.assertTrue((self.stage / 'run.preparing/prepared.json').is_file())
        self.assertEqual(job.status(self.stage)['state'], 'not_prepared')
        self.assertFalse((self.stage / 'started.json').exists())

    def test_detached_start_survives_start_command_exit_and_never_trains_twice(self):
        self.prepare(delay=.5)
        # This process is the stand-in for an SSH command which exits promptly.
        result = subprocess.run([sys.executable, '-B', str(BASE / 'remote_job.py'),
                                 'start', '--stage', str(self.stage)],
                                capture_output=True, text=True, timeout=5, check=True)
        row = json.loads(result.stdout.removeprefix(job.MARKER))
        self.assertEqual(row['state'], 'starting')
        self.assertEqual(os.getsid(row['supervisor_pid']), row['supervisor_pid'])
        job.start(self.stage)
        job.start(self.stage)
        final = self.wait_terminal()
        self.assertEqual(final['state'], 'complete', final)
        self.assertTrue(final['execution_complete'])
        self.assertEqual(len(final['archives']), 1)
        archive = final['archives'][0]
        self.assertEqual(verify_archive(Path(archive['path']))['sha256'], archive['sha256'])
        self.assertEqual(job.start(self.stage)['state'], 'complete')
        self.assertEqual((self.remote_root / 'results/calls.txt').read_text().splitlines(),
                         ['controlled fake learning call'])

    def test_archived_scientific_failure_is_returnable(self):
        self.prepare(mode='failed')
        job.start(self.stage)
        final = self.wait_terminal()
        self.assertEqual(final['state'], 'failed', final)
        self.assertFalse(final['execution_complete'])
        self.assertTrue(final['archives'][0]['path'].endswith('_failure_full.zip'))

    def test_unarchived_crash_never_synthesizes_or_restarts_a_run(self):
        self.prepare(mode='crash')
        job.start(self.stage)
        final = self.wait_terminal()
        self.assertEqual(final['state'], 'failed_no_archive', final)
        self.assertEqual(final['archives'], [])
        self.assertFalse((self.remote_root.parent / (self.remote_root.name + '_failure_full.zip')).exists())
        self.assertEqual(job.start(self.stage)['state'], 'failed_no_archive')
        self.assertEqual(len((self.remote_root / 'results/calls.txt').read_text().splitlines()), 1)

    def test_signal_killed_learning_leader_is_not_reported_complete(self):
        self.prepare(mode='signal')
        job.start(self.stage)
        final = self.wait_terminal()
        self.assertEqual(final['state'], 'failed_no_archive')
        self.assertEqual(final['returncode'], -9)
        self.assertIn('descendant state is uncertain', final['error']['message'])

    def test_stale_started_receipt_is_interrupted_not_restarted(self):
        self.prepare()
        job.publish(self.stage / 'started.json', {'fixture': 'abandoned permanent start receipt'})
        self.assertEqual(job.status(self.stage)['state'], 'interrupted')
        self.assertEqual(job.start(self.stage)['state'], 'interrupted')
        self.assertFalse((self.remote_root / 'results/calls.txt').exists())

    def test_dead_prestart_supervisor_is_interrupted_without_spawn_loop(self):
        self.prepare()
        expired = datetime.now(timezone.utc) - timedelta(seconds=job.STARTUP_SECONDS + 1)
        job.publish(self.stage / 'spawn.json', {'process': None, 'requested_at': expired.isoformat(),
                                              'fixture': 'supervisor failed before learning'})
        self.assertEqual(job.status(self.stage)['state'], 'interrupted')
        self.assertEqual(job.start(self.stage)['state'], 'interrupted')
        self.assertFalse((self.remote_root / 'results/calls.txt').exists())

    def test_status_log_offsets_are_bounded_and_do_not_mutate_scientific_run(self):
        self.prepare()
        before = {p.relative_to(self.remote_root): job.sha(p)
                  for p in self.remote_root.rglob('*') if p.is_file()}
        raw = b'x' * (job.LOG_CHUNK + 10)
        (self.stage / 'remote-console.log').write_bytes(raw)
        first = job.status(self.stage, 0)
        self.assertEqual(len(first['log']), job.LOG_CHUNK)
        self.assertTrue(first['more_log'])
        second = job.status(self.stage, first['next_offset'])
        self.assertEqual(second['log'], 'x' * 10)
        self.assertFalse(second['more_log'])
        self.assertEqual(second['next_offset'], len(raw))
        after = {p.relative_to(self.remote_root): job.sha(p)
                 for p in self.remote_root.rglob('*') if p.is_file()}
        self.assertEqual(after, before)


if __name__ == '__main__':
    unittest.main(verbosity=2)
