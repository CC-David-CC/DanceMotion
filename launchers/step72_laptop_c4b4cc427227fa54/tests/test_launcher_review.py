"""Independent launcher checks with real archives and controlled local processes.

No SSH connection, native Blender render, CUDA operation, or optimizer update is
performed.  Transfers use ordinary files; the capture process is a tiny explicit
fixture, not an emulation of the scientific capture verifier.
"""
from __future__ import annotations

import fcntl
import hashlib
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
sys.path.insert(0, str(BASE))
try:
    spec = importlib.util.spec_from_file_location('step72_launcher_review_target', BASE / 'launch.py')
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    spec = importlib.util.spec_from_file_location('step72_bootstrap_review_target', BASE / '__main__.py')
    bootstrap = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bootstrap)
finally:
    sys.path.pop(0)


class Console:
    def __init__(self):
        self.lines = []

    def write(self, text):
        self.lines.append(str(text))


class FileTransport:
    """SCP fixture with a real copied archive and optional broken transfer."""
    def __init__(self, *, interrupted=False, corrupt=False):
        self.calls = []
        self.interrupted = interrupted
        self.corrupt = corrupt

    def scp(self, source, destination):
        self.calls.append((source, str(destination)))
        path = Path(source.split(':', 1)[1])
        if self.interrupted:
            Path(destination).write_bytes(path.read_bytes()[:37])
            self.interrupted = False
            raise ConnectionError('controlled interrupted SCP')
        if self.corrupt:
            Path(destination).write_bytes(b'controlled corrupt return')
        else:
            shutil.copyfile(path, destination)


class LauncherReview(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.state = self.base / 'state'
        self.state.mkdir()
        self.session_id = 'step72_laptop_controlled_review'
        self.session = {
            'session_id': self.session_id,
            'local_run': str(self.base / 'laptop-runs' / self.session_id),
            'return_directory': str(self.base / 'returned'),
        }
        self.remote = {'session_id': self.session_id, 'stage': str(self.base / 'remote' / self.session_id)}
        self.console = Console()

    def archive(self, *, complete=True, failure=False):
        root = Path(self.remote['stage']) / 'run' / self.session_id
        (root / 'results').mkdir(parents=True)
        (root / 'source.txt').write_text('Controlled archive fixture; no trained model.\n')
        if complete:
            (root / 'results/run_report.json').write_text(json.dumps({
                'status': 'STEP72_COVERAGE_COMPARISON_COMPLETE', 'execution_complete': True}))
        else:
            (root / 'results/failure.json').write_text(json.dumps({'fixture': 'incomplete scientific stage'}))
        suffix = '_failure_full.zip' if failure else '_full.zip'
        result = launcher.create_archive(root, root.parent / (root.name + suffix))
        status = {'session_id': self.session_id, 'state': 'failed' if failure else 'complete',
                  'archives': [{**result, 'path': result['archive']}]}
        return Path(result['archive']), status

    def test_successful_return_keeps_scientific_outcome_and_actual_archive_verification(self):
        archive, status = self.archive()
        result = launcher.collect_remote(self.state, self.session, self.remote,
                                         FileTransport(), status, self.console)
        self.assertEqual(result['status'], 'COMPLETE')
        self.assertEqual(result['sha256'], launcher.sha(archive))
        self.assertTrue(result['all_payload_crc_and_sha256_checked'])
        self.assertEqual(launcher.read_json(self.state / 'returned.json')['status'], 'COMPLETE')
        self.assertTrue(Path(result['archive']).is_absolute())
        self.assertEqual(Path(result['archive']).parent, Path(self.session['return_directory']))

    def test_failed_scientific_run_returns_full_archive_without_claiming_success(self):
        _, status = self.archive(complete=False, failure=True)
        result = launcher.collect_remote(self.state, self.session, self.remote,
                                         FileTransport(), status, self.console)
        self.assertEqual(result['status'], 'FAILED_WITH_FULL_ARCHIVE')
        self.assertTrue(result['all_payload_crc_and_sha256_checked'])

    def test_completion_claim_without_completed_report_is_rejected(self):
        _, status = self.archive(complete=False)
        with self.assertRaisesRegex(RuntimeError, 'claims completion'):
            launcher.collect_remote(self.state, self.session, self.remote,
                                    FileTransport(), status, self.console)
        self.assertFalse((self.state / 'returned.json').exists())

    def test_corrupt_return_is_not_published_under_final_name(self):
        archive, status = self.archive()
        with self.assertRaises(Exception):
            launcher.collect_remote(self.state, self.session, self.remote,
                                    FileTransport(corrupt=True), status, self.console)
        self.assertFalse((Path(self.session['return_directory']) / archive.name).exists())
        self.assertFalse((self.state / 'returned.json').exists())

    def test_interrupted_scp_can_retry_same_archive_without_partial_final_name(self):
        archive, status = self.archive()
        transport = FileTransport(interrupted=True)
        with self.assertRaises(ConnectionError):
            launcher.collect_remote(self.state, self.session, self.remote,
                                    transport, status, self.console)
        destination = Path(self.session['return_directory']) / archive.name
        self.assertFalse(destination.exists())
        result = launcher.collect_remote(self.state, self.session, self.remote,
                                         transport, status, self.console)
        self.assertEqual(result['status'], 'COMPLETE')
        self.assertEqual(len(transport.calls), 2)
        self.assertNotEqual(transport.calls[0][1], transport.calls[1][1])
        self.assertEqual(transport.calls[0][0], transport.calls[1][0])

    def test_preexisting_verified_local_return_is_reused_without_scp(self):
        archive, status = self.archive()
        directory = Path(self.session['return_directory'])
        directory.mkdir()
        shutil.copyfile(archive, directory / archive.name)
        transport = FileTransport()
        result = launcher.collect_remote(self.state, self.session, self.remote,
                                         transport, status, self.console)
        self.assertEqual(result['status'], 'COMPLETE')
        self.assertEqual(transport.calls, [])

    def test_uncertain_remote_job_never_requests_retraining(self):
        actions = []
        def helper(action, *args):
            actions.append(action)
            return {'session_id': self.session_id, 'state': 'interrupted',
                    'log': '', 'next_offset': 0, 'archives': []}
        transport = types.SimpleNamespace(helper=helper)
        with self.assertRaisesRegex(RuntimeError, 'will not be trained again'):
            launcher.monitor(self.state, self.session, self.remote, transport, self.console)
        self.assertEqual(actions, ['status'])

    def test_network_reconnection_keeps_same_job_and_retrieves_terminal_result(self):
        actions, statuses = [], iter([
            ConnectionError('controlled unavailable network'),
            {'session_id': self.session_id, 'state': 'running', 'log': 'progress\n', 'next_offset': 9},
            {'session_id': self.session_id, 'state': 'complete', 'log': '', 'next_offset': 9},
        ])
        def helper(action, *args):
            actions.append((action, args))
            value = next(statuses)
            if isinstance(value, Exception):
                raise value
            return value
        transport = types.SimpleNamespace(helper=helper)
        expected = {'status': 'COMPLETE', 'archive': str(self.base / 'verified.zip')}
        with patch.object(launcher.time, 'sleep'), \
                patch.object(launcher, 'collect_remote', return_value=expected) as collect:
            self.assertIs(launcher.monitor(self.state, self.session, self.remote,
                                           transport, self.console), expected)
        self.assertEqual([a for a, _ in actions], ['status', 'status', 'status'])
        self.assertTrue(all(self.remote['stage'] in args for _, args in actions))
        collect.assert_called_once()

    def test_permanent_remote_helper_error_is_not_retried_as_network_failure(self):
        transport = launcher.Transport(self.console)
        self.addCleanup(shutil.rmtree, transport.socket_directory)
        output = launcher.MARKER + json.dumps({'state': 'error', 'ok': False,
                                               'error': 'controlled checksum differs'}) + '\n'
        command_result = types.SimpleNamespace(returncode=1, stdout=output)
        with patch.object(launcher.subprocess, 'run', return_value=command_result):
            with self.assertRaises(RuntimeError) as observed:
                transport.ssh(['python3', '-B', '/fixture/remote_job.py', 'status'])
        self.assertIn('checksum differs', str(observed.exception))

    def test_actual_ssh_connection_failure_remains_reconnectable(self):
        transport = launcher.Transport(self.console)
        self.addCleanup(shutil.rmtree, transport.socket_directory)
        command_result = types.SimpleNamespace(returncode=255, stdout='')
        with patch.object(launcher.subprocess, 'run', return_value=command_result):
            with self.assertRaises(ConnectionError):
                transport.ssh(['python3', '-B', '/fixture/remote_job.py', 'status'])

    def test_saved_remote_start_bypasses_capture_and_preflight_on_reconnect(self):
        launcher.save_json(self.state / 'remote_start_requested.json', {'session_id': self.session_id})
        launcher.save_json(self.state / 'remote_session.json', self.remote)
        result = {'status': 'COMPLETE', 'archive': str(self.base / 'verified.zip'),
                  'archive_bytes': 123, 'sha256': 'a' * 64}
        transport = types.SimpleNamespace(stage=None)
        with patch.object(launcher, 'session_for', return_value=self.session), \
                patch.object(launcher, 'Transport', return_value=transport), \
                patch.object(launcher, 'capture_local', side_effect=AssertionError('capture repeated')), \
                patch.object(launcher, 'bind_remote', side_effect=AssertionError('remote rebound')), \
                patch.object(launcher, 'monitor', return_value=result) as monitor, \
                patch.object(launcher.shutil, 'which', return_value='/fixture/ssh'):
            self.assertEqual(launcher.execute(self.base, self.state, self.console, -1), 0)
        monitor.assert_called_once()
        self.assertEqual(transport.stage, Path(self.remote['stage']))

    def test_remote_preflight_failure_stops_before_capture(self):
        transport = types.SimpleNamespace(helper=lambda *args: {'ok': False, 'error': 'controlled CUDA unavailable'})
        with patch.object(launcher, 'session_for', return_value=self.session), \
                patch.object(launcher, 'Transport', return_value=transport), \
                patch.object(launcher, 'bind_remote', return_value=self.remote), \
                patch.object(launcher, 'capture_local', side_effect=AssertionError('captured before preflight')), \
                patch.object(launcher.shutil, 'which', return_value='/fixture/ssh'):
            with self.assertRaisesRegex(RuntimeError, 'preflight did not pass'):
                launcher.execute(self.base, self.state, self.console, -1)
        self.assertFalse((self.state / 'capture_started.json').exists())

    def test_local_capture_calls_installed_binary_without_copying_resources(self):
        root = Path(self.session['local_run'])
        root.mkdir(parents=True)
        (root / 'run.py').write_text(
            "import json,sys\nfrom pathlib import Path\n"
            "p=Path(__file__).resolve().parent\n"
            "(p/'results').mkdir()\n"
            "(p/'results/capture_ready.json').write_text(json.dumps({'fixture_argv':sys.argv[1:]}))\n"
            "print('controlled capture fixture completed',flush=True)\n")
        with (self.state / 'owner.lock').open('a+b') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with patch.object(launcher.shutil, 'which', return_value='/usr/bin/blender'), \
                    patch.object(launcher.shutil, 'disk_usage', return_value=types.SimpleNamespace(free=20 * launcher.GIB)):
                actual = launcher.capture_local(self.base, self.state, self.session, {}, self.console, lock.fileno())
        argv = launcher.read_json(root / 'results/capture_ready.json')['fixture_argv']
        self.assertEqual(actual, root)
        self.assertEqual(argv, ['--stage', 'capture', '--device', 'cuda:0',
                                '--blender', str(Path('/usr/bin/blender').resolve())])
        self.assertFalse((self.state / 'blender').exists())
        self.assertTrue((self.state / 'capture_started.json').is_file())
        with patch.object(launcher.subprocess, 'Popen', side_effect=AssertionError('completed capture repeated')):
            self.assertEqual(launcher.capture_local(self.base, self.state, self.session, {}, self.console, -1), root)

    def test_failed_local_copy_interruption_leaves_no_final_filename(self):
        root = Path(self.session['local_run'])
        root.mkdir(parents=True)
        (root / 'failure.txt').write_text('controlled local capture failure\n')
        source = root.parent / (root.name + '_failure_full.zip')
        launcher.create_archive(root, source)
        def interrupted(incoming, outgoing, *args, **kwargs):
            outgoing.write(incoming.read(31))
            raise OSError('controlled full local disk')
        with patch.object(launcher.shutil, 'copyfileobj', side_effect=interrupted):
            with self.assertRaisesRegex(OSError, 'full local disk'):
                launcher.copy_local_failure(self.state, self.session, self.console)
        self.assertFalse((Path(self.session['return_directory']) / source.name).exists())
        result = launcher.copy_local_failure(self.state, self.session, self.console)
        self.assertEqual(result['status'], 'LOCAL_CAPTURE_FAILED_WITH_FULL_ARCHIVE')
        self.assertEqual(result['sha256'], launcher.sha(source))

    def test_bootstrap_same_package_different_filename_preserves_saved_session(self):
        files = {'launch.py': b"print('controlled fixture')\n", 'nested/data.txt': b'fixture\n'}
        manifest = {name: hashlib.sha256(value).hexdigest() for name, value in files.items()}
        archive = self.base / 'download.zip'
        with ZipFile(archive, 'w') as z:
            for name, value in files.items():
                z.writestr(name, value)
            z.writestr('SHA256SUMS.json', json.dumps(manifest, sort_keys=True).encode())
        renamed = self.base / 'download (1).zip'
        shutil.copyfile(archive, renamed)
        parent = self.base / 'launchers'
        installed = bootstrap.install(archive, parent)
        (installed / 'state').mkdir()
        (installed / 'state/session.json').write_text('{"fixture_session":"preserved"}\n')
        self.assertEqual(bootstrap.install(renamed, parent), installed)
        self.assertEqual(json.loads((installed / 'state/session.json').read_text()),
                         {'fixture_session': 'preserved'})
        (installed / 'launch.py').write_bytes(b'changed after installation\n')
        with self.assertRaisesRegex(RuntimeError, 'Installed launcher file changed'):
            bootstrap.install(renamed, parent)


if __name__ == '__main__':
    unittest.main()
