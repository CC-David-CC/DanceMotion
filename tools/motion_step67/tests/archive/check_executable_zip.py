"""Exercise the actual ZIP entry point through its honest missing-engine stop."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent / 'step67_package'
SOURCE = HERE.parent / 'step67_test_project'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


manifest = json.loads((PACKAGE / 'SHA256SUMS.json').read_bytes())
assert all(sha(PACKAGE / name) == value for name, value in manifest.items())
archive_path = HERE / 'launcher_candidate.zip'
with ZipFile(archive_path, 'x', compression=ZIP_DEFLATED) as archive:
    for name in sorted([*manifest, 'SHA256SUMS.json']):
        item = ZipInfo(name, (2026, 1, 1, 0, 0, 0))
        item.compress_type = ZIP_DEFLATED
        item.external_attr = 0o100644 << 16
        archive.writestr(item, (PACKAGE / name).read_bytes())
with ZipFile(archive_path) as archive:
    assert archive.testzip() is None
    assert set(archive.namelist()) == set(manifest) | {'SHA256SUMS.json'}

with tempfile.TemporaryDirectory(prefix='step67-zip-launcher-check-') as folder:
    root = Path(folder)
    checkpoint = json.loads((PACKAGE / 'checkpoint.json').read_bytes())['files']
    migration = json.loads((PACKAGE / 'migration.json').read_bytes())['files']
    for relative, expected in checkpoint.items():
        original = PACKAGE / migration[relative]['fixture'] if relative in migration else SOURCE / relative
        assert sha(original) == expected, relative
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, destination)
    no_engine_path = root / 'empty_path'
    no_engine_path.mkdir()
    result = subprocess.run([sys.executable, '-B', str(archive_path), '--project', str(root)],
                            capture_output=True, text=True, timeout=45,
                            env={**os.environ, 'PATH': str(no_engine_path),
                                 'PYTHONDONTWRITEBYTECODE': '1'})
    output = result.stdout + result.stderr
    assert result.returncode == 1, output
    assert 'STEP67_PACKAGE_INSTALLED' in output, output
    assert 'Use the existing Blender 5.0.1 on PATH' in output, output
    assert 'STEP67_PREFLIGHT_STOP no_new_capture_outputs_created' in output, output
    assert 'NEW_MOTION_FIVE_CAMERA_ATLAS_VERIFIED' not in output
    assert not (root / 'data/motion_step67').exists()
    assert not (root / 'data/step67_recording_installation.json').exists()
    assert all(sha(root / relative) == expected for relative, expected in checkpoint.items())
    installed = root / 'tools/motion_step67'
    assert all((installed / name).read_bytes() == (PACKAGE / name).read_bytes()
               for name in [*manifest, 'SHA256SUMS.json'])
    receipt = {
        'schema': 'dancemotion.step67.executable_zip_stop_check.v1',
        'status': 'STEP67_EXECUTABLE_ZIP_STOP_CHECK_PASSED',
        'native_engine': 'deliberately absent from this test subprocess PATH',
        'tested_zip_sha256': sha(archive_path),
        'entrypoint_sha256': sha(PACKAGE / '__main__.py'),
        'runner_sha256': sha(PACKAGE / 'run.py'),
        'test_source_sha256': sha(Path(__file__)),
        'package_installed_exactly': True,
        'guarded_input_files_unchanged': len(checkpoint),
        'capture_outputs_created': False,
        'migration_performed': False,
        'native_execution': False,
        'successful_capture_claimed': False,
        'returncode': result.returncode,
        'scope': 'Actual Python ZIP launch, manifest installation, and clear missing-engine stop. Does not test or simulate a native Blender run.',
    }
    with (HERE / 'executable_zip_stop_check.json').open('x') as stream:
        json.dump(receipt, stream, indent=2)
        stream.write('\n')
    print(json.dumps(receipt, indent=2))
