"""Actual short child-process tests of Step66 execute(); no physics engine."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest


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


HARNESS = r'''
import json, os
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
import run
project = Path(sys.argv[2])
child = sys.argv[3]
try:
    receipt = run.execute(project, [sys.executable, '-u', '-B', '-c', child],
                          dict(os.environ), project / 'execution.log')
except BaseException as error:
    print('FIXTURE_EXCEPTION ' + type(error).__name__, flush=True)
    raise SystemExit(111)
print('FIXTURE_RECEIPT ' + json.dumps(receipt), flush=True)
'''


class ChildOwnership(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.project = Path(self.temporary.name)
        self.children = []
        self.child_pids = []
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
        process = subprocess.Popen(
            [sys.executable, '-u', '-B', '-c', HARNESS, str(PACKAGE), str(self.project), child],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, start_new_session=True,
        )
        self.children.append(process)
        return process

    def wait_for_child(self, process):
        pid_path = self.project / 'child.pid'
        deadline = time.monotonic() + 8.
        while time.monotonic() < deadline:
            if pid_path.exists() and pid_path.read_text().strip():
                pid = int(pid_path.read_text())
                self.child_pids.append(pid)
                return pid
            if process.poll() is not None:
                output, _ = process.communicate(timeout=1)
                self.fail('Harness exited before the child was ready: ' + output)
            time.sleep(.02)
        self.fail('Constructed child did not become ready in bounded time')

    def test_successful_short_child_is_logged_and_reaped(self):
        child = 'import os; print("CONSTRUCTED_CHILD_OUTPUT", flush=True)'
        process = self.launch(child)
        output, _ = process.communicate(timeout=8)
        self.assertEqual(process.returncode, 0, output)
        line = next(line for line in output.splitlines() if line.startswith('FIXTURE_RECEIPT '))
        receipt = json.loads(line.removeprefix('FIXTURE_RECEIPT '))
        self.assertEqual(receipt['returncode'], 0)
        self.assertEqual(receipt['command'][-1], child)
        self.assertEqual((self.project / 'execution.log').read_bytes(), b'CONSTRUCTED_CHILD_OUTPUT\n')
        recorded = json.loads((self.project / 'native_process.json').read_text())
        self.assertEqual(recorded['command'], receipt['command'])
        self.assertEqual(recorded['returncode'], 0)
        self.assertTrue(recorded['child_exit_observed'])

    def test_nonzero_child_exit_preserves_log_and_fails(self):
        process = self.launch('import sys; print("CONSTRUCTED_FAILURE", flush=True); sys.exit(7)')
        output, _ = process.communicate(timeout=8)
        self.assertEqual(process.returncode, 111, output)
        self.assertIn('FIXTURE_EXCEPTION CalledProcessError', output)
        self.assertEqual((self.project / 'execution.log').read_bytes(), b'CONSTRUCTED_FAILURE\n')
        recorded = json.loads((self.project / 'native_process.json').read_text())
        self.assertEqual(recorded['returncode'], 7)
        self.assertTrue(recorded['child_exit_observed'])
        self.assertEqual(recorded['command'][-1], 'import sys; print("CONSTRUCTED_FAILURE", flush=True); sys.exit(7)')

    def interrupted(self, ignore_term):
        child = '''import os, signal, time
from pathlib import Path
{}Path('child.pid').write_text(str(os.getpid()))
print('CONSTRUCTED_INTERRUPT_READY', flush=True)
while True:
    time.sleep(.05)
'''.format('signal.signal(signal.SIGTERM, signal.SIG_IGN)\n' if ignore_term else '')
        process = self.launch(child)
        pid = self.wait_for_child(process)
        os.kill(process.pid, signal.SIGINT)
        output, _ = process.communicate(timeout=12)
        self.assertEqual(process.returncode, 111, output)
        self.assertIn('FIXTURE_EXCEPTION KeyboardInterrupt', output)
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)
        self.assertIn(b'CONSTRUCTED_INTERRUPT_READY', (self.project / 'execution.log').read_bytes())
        recorded = json.loads((self.project / 'native_process.json').read_text())
        self.assertEqual(recorded['returncode'], -signal.SIGKILL if ignore_term else -signal.SIGTERM)
        self.assertTrue(recorded['child_exit_observed'])
        self.assertEqual(recorded['command'][-1], child)

    def test_interrupt_terminates_and_reaps_cooperative_child(self):
        self.interrupted(False)

    def test_interrupt_kills_and_reaps_child_that_ignores_sigterm(self):
        self.interrupted(True)


def main():
    source_names = ('run.py', 'dm66_common.py', 'dm66_results.py')
    source_before = {name: hashlib.sha256((PACKAGE / name).read_bytes()).hexdigest() for name in source_names}
    output = io.StringIO()
    result = unittest.TextTestRunner(stream=output, verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(ChildOwnership))
    source_after = {name: hashlib.sha256((PACKAGE / name).read_bytes()).hexdigest() for name in source_names}
    unchanged = source_before == source_after
    success = result.wasSuccessful() and unchanged
    report = {
        'schema': 'dancemotion.step66.actual_child_process_boundary_tests.v1',
        'tested_source_sha256': source_before,
        'tested_source_unchanged': unchanged,
        'test_program_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'tests_run': result.testsRun, 'failures': len(result.failures), 'errors': len(result.errors),
        'successful': success,
        'scope': 'Actual execute() subprocess behavior using tiny constructed standard-library Python children. Tests check success, failure logging, SIGINT cleanup, SIGTERM handling and forced kill/reaping. No MuJoCo import, physics controller, simulator, renderer or scientific qualification.',
        'log': output.getvalue(),
    }
    print(output.getvalue(), end='')
    if ARGS.output:
        with ARGS.output.open('x') as stream:
            stream.write(json.dumps(report, indent=2) + '\n')
        print('PROCESS_OWNERSHIP_TEST_REPORT', ARGS.output)
    else:
        print('PROCESS_OWNERSHIP_TEST_RESULT', result.testsRun, 'tests', 'passed' if success else 'failed')
    return 0 if success else 1


if __name__ == '__main__':
    raise SystemExit(main())
