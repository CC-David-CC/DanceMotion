"""Exercise the real launcher-to-shell-to-Python bootstrap boundary locally.

The ssh/scp executables below are explicitly local transport surrogates: ssh
executes the final command through /bin/sh and the actual python3 interpreter;
scp copies fixture bytes. No user host, SSH daemon, Blender, CUDA, or training is
used. Production bind_remote, Transport.ssh/python/bootstrap/upload and the
ordinary remote_bootstrap.py source run unchanged.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
try:
    spec = importlib.util.spec_from_file_location('step72_real_bootstrap_transport_test', BASE / 'launch.py')
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
finally:
    sys.path.pop(0)


SSH_SURROGATE = r'''import json,os,subprocess,sys
from pathlib import Path
trace=Path(os.environ['DM72_TEST_TRACE'])
assert sys.argv[-2]=='llm-60', 'Unexpected SSH target in local fixture'
command=sys.argv[-1]
with trace.open('a') as f:
 f.write(json.dumps({'kind':'ssh','command':command})+'\n')
environment=dict(os.environ,HOME=os.environ['DM72_TEST_REMOTE_HOME'])
result=subprocess.run(['/bin/sh','-c',command],cwd=environment['HOME'],
                      env=environment,stderr=subprocess.PIPE,text=True)
if result.stderr:sys.stderr.write(result.stderr)
with trace.open('a') as f:
 f.write(json.dumps({'kind':'ssh_exit','returncode':result.returncode,'stderr':result.stderr})+'\n')
raise SystemExit(result.returncode)
'''

SCP_SURROGATE = r'''import json,os,sys
from pathlib import Path
arguments=sys.argv[sys.argv.index('--')+1:]
assert len(arguments)==2
source,destination=arguments
assert destination.startswith('llm-60:'), 'Only fixture uploads are supported'
target=Path(destination.split(':',1)[1])
data=Path(source).read_bytes()
if os.environ.get('DM72_TEST_CORRUPT_UPLOAD')=='1':data+=b'\nCONTROLLED_CORRUPTION\n'
with target.open('xb') as f:f.write(data)
with Path(os.environ['DM72_TEST_TRACE']).open('a') as f:
 f.write(json.dumps({'kind':'scp','source':source,'destination':str(target)})+'\n')
'''

# Exact evaluated Python source from launch.py:223 in the issued ZIP with outer
# SHA256 17d235f040e7a7fba6e7b37800ceffc89857fbcc63e33945d4d3b5521cd1c97f.
# The ordinary outer string intentionally reproduces its broken inner newline.
ISSUED_STAGE_SOURCE = """import json,os,sys
from pathlib import Path
p=Path(sys.argv[1]); expected=json.loads(sys.argv[2])
for a in (p,*p.parents):
 if a.is_symlink():raise RuntimeError('Symlink remote stage')
owner=p/'laptop_session.json'
if p.exists():
 if not owner.is_file() or json.loads(owner.read_text())!=expected:raise RuntimeError('Existing remote directory belongs to another session')
else:
 p.mkdir(parents=True,exist_ok=False)
 with owner.open('x') as f:
  json.dump(expected,f,sort_keys=True);f.write('\n');f.flush();os.fsync(f.fileno())
print('STEP72_LAPTOP_JSON '+json.dumps({'stage':str(p),'session_id':expected['session_id']}))
"""


class Console:
    def __init__(self):
        self.lines = []

    def write(self, text):
        self.lines.append(str(text))


class SSHBootstrap(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='step72-bootstrap-test-')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.bin = self.root / 'bin'
        self.bin.mkdir()
        self.laptop_home = self.root / 'laptop home'
        self.remote_home = self.root / "remote home 'quoted'"
        self.laptop_home.mkdir()
        self.remote_home.mkdir()
        self.trace = self.root / 'transport.jsonl'
        (self.bin / 'python3').symlink_to(Path(sys.executable).resolve())
        for name, source in (('ssh', SSH_SURROGATE), ('scp', SCP_SURROGATE)):
            executable = self.bin / name
            executable.write_text('#!' + sys.executable + '\n' + source, encoding='utf-8')
            executable.chmod(0o700)
        environment = patch.dict(os.environ, {
            'PATH': str(self.bin), 'HOME': str(self.laptop_home),
            'DM72_TEST_REMOTE_HOME': str(self.remote_home), 'DM72_TEST_TRACE': str(self.trace),
            'PYTHONDONTWRITEBYTECODE': '1', 'DM72_TEST_CORRUPT_UPLOAD': '0',
        })
        environment.start()
        self.addCleanup(environment.stop)
        self.console = Console()
        self.transport = launcher.Transport(self.console)
        self.addCleanup(shutil.rmtree, self.transport.socket_directory)
        self.stage = self.remote_home / 'Projects/DanceMotion/remote-jobs/step72_transport_fixture'

    def events(self, kind=None):
        rows = [json.loads(line) for line in self.trace.read_text().splitlines()] if self.trace.exists() else []
        return rows if kind is None else [row for row in rows if row['kind'] == kind]

    def owner(self):
        return {'session_id': self.stage.name, 'stage': str(self.stage), 'host': 'llm-60',
                'remote_home': str(self.remote_home), 'remote_hostname': 'fixture "quoted"\nsecond line',
                'launcher_manifest_sha256': 'e' * 64}

    def ensure_stage(self):
        expected = self.owner()
        return self.transport.bootstrap('ensure-stage', self.stage, json.dumps(expected)), expected

    def test_issued_source_reproduces_exact_error_before_creating_stage(self):
        self.assertEqual(hashlib.sha256(ISSUED_STAGE_SOURCE.encode()).hexdigest(),
                         'ec29be6a01e258889d89bd7f5e2ac18080cb192450f2bbe05e90549ef86f7d98')
        with self.assertRaisesRegex(SyntaxError, 'unterminated string literal'):
            compile(ISSUED_STAGE_SOURCE, '<issued remote code>', 'exec')
        with self.assertRaises(RuntimeError):
            self.transport.python(ISSUED_STAGE_SOURCE, self.stage, json.dumps(self.owner()))
        self.assertFalse(self.stage.exists())
        failed = self.events('ssh_exit')[-1]
        self.assertEqual(failed['returncode'], 1)
        self.assertIn('unterminated string literal (detected at line 12)', failed['stderr'])

    def test_actual_bind_uploads_helpers_and_reenters_with_python3_only(self):
        self.assertIsNone(shutil.which('python'))
        self.assertEqual(shutil.which('python3'), str(self.bin / 'python3'))
        state = self.root / 'state'
        state.mkdir()
        session = {'session_id': self.stage.name, 'launcher_manifest_sha256': 'c' * 64}
        bound = launcher.bind_remote(BASE, state, session, self.transport)
        self.assertEqual(bound['stage'], str(self.stage))
        self.assertEqual(bound['remote_home'], str(self.remote_home))
        self.assertEqual(json.loads((self.stage / 'laptop_session.json').read_text()), bound)
        self.assertEqual(json.loads((state / 'remote_session.json').read_text()), bound)
        for name in ('remote_job.py', 'archive_run.py'):
            self.assertEqual((self.stage / name).read_bytes(), (BASE / name).read_bytes())
        self.assertEqual(len(self.events('scp')), 2)
        self.assertEqual(launcher.bind_remote(BASE, state, session, self.transport), bound)
        self.assertEqual(len(self.events('scp')), 2, 'Reentry should reuse already verified helpers')
        source = (BASE / 'remote_bootstrap.py').read_text(encoding='utf-8')
        for row in self.events('ssh'):
            arguments = shlex.split(row['command'])
            self.assertEqual(arguments[:3], ['python3', '-B', '-c'])
            self.assertEqual(arguments[3], source, 'Remote module source must cross the shell unchanged')

    def test_stage_json_newlines_and_quotes_roundtrip_and_reenter(self):
        result, expected = self.ensure_stage()
        self.assertEqual(result, {'stage': str(self.stage), 'session_id': self.stage.name})
        owner = self.stage / 'laptop_session.json'
        raw = owner.read_bytes()
        self.assertTrue(raw.endswith(b'\n'))
        self.assertEqual(json.loads(raw), expected)
        again = self.transport.bootstrap('ensure-stage', self.stage, json.dumps(expected))
        self.assertEqual(again, result)
        self.assertEqual(owner.read_bytes(), raw)

    def test_permanent_owner_error_is_structured_and_preserves_existing_bytes(self):
        _, expected = self.ensure_stage()
        before = (self.stage / 'laptop_session.json').read_bytes()
        different = dict(expected, launcher_manifest_sha256='f' * 64)
        with self.assertRaisesRegex(RuntimeError, 'belongs to another session') as caught:
            self.transport.bootstrap('ensure-stage', self.stage, json.dumps(different))
        self.assertNotIsInstance(caught.exception, ConnectionError)
        records = [launcher.parse_record(line) for line in self.console.lines
                   if line.startswith(launcher.MARKER)]
        self.assertEqual(records[-1]['state'], 'error')
        self.assertFalse(records[-1]['ok'])
        self.assertEqual((self.stage / 'laptop_session.json').read_bytes(), before)

    def test_actual_upload_checks_bytes_and_reuses_verified_target(self):
        self.ensure_stage()
        source = self.root / "payload 'quoted' source.bin"
        data = bytes(range(256)) + b'\nreal transfer fixture\n'
        source.write_bytes(data)
        target = self.stage / "payload 'quoted' destination.bin"
        self.transport.upload(source, target)
        self.assertEqual(target.read_bytes(), data)
        self.assertEqual(len(self.events('scp')), 1)
        self.transport.upload(source, target)
        self.assertEqual(len(self.events('scp')), 1)
        self.assertEqual(target.read_bytes(), data)
        self.assertFalse(list(self.stage.glob(target.name + '.upload-*')))

    def test_corrupted_scp_cannot_publish_final_upload(self):
        self.ensure_stage()
        source = self.root / 'source.bin'
        source.write_bytes(b'original bytes\n')
        target = self.stage / 'destination.bin'
        with patch.dict(os.environ, {'DM72_TEST_CORRUPT_UPLOAD': '1'}):
            with self.assertRaisesRegex(RuntimeError, 'Uploaded bytes differ') as caught:
                self.transport.upload(source, target)
        self.assertNotIsInstance(caught.exception, ConnectionError)
        self.assertFalse(target.exists())
        retained = list(self.stage.glob(target.name + '.upload-*'))
        self.assertEqual(len(retained), 1)
        self.assertNotEqual(retained[0].read_bytes(), source.read_bytes())
        self.assertEqual(source.read_bytes(), b'original bytes\n')


if __name__ == '__main__':
    unittest.main()
