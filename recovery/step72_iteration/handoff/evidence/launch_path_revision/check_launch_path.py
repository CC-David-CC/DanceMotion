"""Focused launch regression; no Blender, GPU, source-data or learning test.

Exercises actual run.run, runtime resolution, process ownership, probe main's
exclusive directory creation, and failure archiving in disposable fixtures.
Blender is a clearly labelled stub which stops before the first bpy.app access;
environment and selection qualification are stubs, and capture deliberately
stops before scientific computation. Fixture checkpoints are not real tensors.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import importlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import types
from unittest.mock import patch

sys.dont_write_bytecode = True
OLD_SHA = '4b45833f1f3cf064730a2dffb3bbc846df1b56069bce6c4d6b4bedfe39928d86'
NEW_ARG = "str(runtime_evidence / 'render_probe')"

STUB = r'''#!/__PYTHON__
"""TEST ONLY: no actual Blender, graphics, data or learning operations."""
from pathlib import Path
import importlib.util, json, sys, traceback, types
if sys.argv[1:] == ['--version']:
    print('Blender 5.0.1\nTEST ONLY: directory-ownership regression stub')
    raise SystemExit(0)
script = Path(sys.argv[sys.argv.index('--python') + 1])
args = sys.argv[sys.argv.index('--') + 1:]
output = Path(args[args.index('--output') + 1]).resolve()
existed = output.exists()
class BeforeNativeAccess(Exception): pass
bpy = types.ModuleType('bpy')
bpy.types = types.SimpleNamespace(RenderEngine=type('RenderEngine', (), {}))
def missing(name):
    if name == 'app': raise BeforeNativeAccess()
    raise AttributeError(name)
bpy.__getattr__ = missing
sys.modules['bpy'] = bpy
spec = importlib.util.spec_from_file_location('actual_probe', script)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
sys.argv = [str(script), '--', *args]
try:
    module.main()
except BeforeNativeAccess:
    assert not existed and output.is_dir()
    with (output / 'test_only_boundary.json').open('x') as f:
        json.dump({'scope':'TEST ONLY; stopped before bpy.app',
                   'actual_probe_created_new_directory':True,
                   'blender_operations_executed':0}, f)
    print('TEST_ONLY_ACTUAL_PROBE_DIRECTORY_BOUNDARY_PASSED')
    raise SystemExit(0)
except BaseException:
    traceback.print_exc()
    raise SystemExit(1)
raise AssertionError('Native-access stop was not reached')
'''


class StopBeforeCapture(RuntimeError):
    pass


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')


def check(source, root, code, executable, required, corrected, archiver):
    root.mkdir()
    for name in sorted(required):
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if name.endswith('.py'):
            shutil.copyfile(source / name, target)
        else:
            target.write_text('{}\n' if name.endswith('.json') else 'TEST ONLY; no scientific data\n')
    (root / 'run.py').write_text(code)
    (root / 'project').mkdir()
    (root / 'experiment.json').write_text(json.dumps({'selection_file_sha256':sha(root / 'selection.json')}))
    write_json(root / 'SHA256SUMS.json', {
        p.relative_to(root).as_posix():sha(p) for p in root.rglob('*') if p.is_file()})
    spec = importlib.util.spec_from_file_location('launch_' + root.name, root / 'run.py')
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    run.environment = lambda device: {'scope':'TEST ONLY; environment fixture', 'device':device}
    selection = types.ModuleType('dm72_selection')
    selection.verify_selection = lambda *_: {'scope':'TEST ONLY; selection fixture'}
    capture = types.ModuleType('dm72_capture')
    def stop(*_):
        raise StopBeforeCapture('TEST ONLY; stop before native capture and learning')
    capture.capture = stop
    observed = None
    with patch.dict(sys.modules, {'dm72_selection':selection, 'dm72_capture':capture}), \
            redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        try:
            run.run('cuda:0', str(executable))
        except Exception as error:
            observed = error
    assert observed is not None
    runtime = root / 'results/runtime'
    failure = json.loads((root / 'results/failure.json').read_text())
    process = json.loads((runtime / 'render_probe.receipt.json').read_text())
    log = (runtime / 'render_probe.log').read_text()
    assert (runtime / 'blender_runtime.json').is_file()
    assert (runtime / 'blender_explicit_version.receipt.json').is_file()
    assert process['process_started'] and process['child_exit_observed']
    command = process['command']
    requested = Path(command[command.index('--output') + 1])
    assert '--require-accelerated' in command
    if corrected:
        assert type(observed) is StopBeforeCapture and failure['active_stage'] == 'native_capture'
        assert process['succeeded'] and process['returncode'] == 0
        assert requested == runtime / 'render_probe'
        assert json.loads((requested / 'test_only_boundary.json').read_text())['actual_probe_created_new_directory']
        assert 'FileExistsError' not in log
    else:
        assert failure['active_stage'] == 'native_runtime'
        assert not process['succeeded'] and process['returncode'] == 1
        assert requested == runtime
        assert 'FileExistsError' in log and 'output.mkdir(parents=True, exist_ok=False)' in log
        assert not (runtime / 'render_probe').exists()
    archive = root.parent / (root.name + '_failure_full.zip')
    receipt = archiver.verify_archive(archive)
    assert Path(str(archive) + '.sha256').read_text().split()[0] == receipt['sha256']
    return {'expected_stop_observed':True, 'active_stage_at_stop':failure['active_stage'],
            'error_type':type(observed).__name__, 'probe_child_returncode':process['returncode'],
            'probe_output_relative':requested.relative_to(root).as_posix(),
            'original_file_exists_failure_observed':'FileExistsError' in log,
            'actual_probe_create_only_directory_boundary_passed':corrected,
            'runtime_logs_and_receipts_retained':True,
            'accelerated_requirement_still_in_command':True,
            'full_failure_archive_verified':receipt['all_payload_crc_and_sha256_checked'],
            'archive_sidecar_matches':True,
            'run_py_sha256':sha(root / 'run.py'),
            'unchanged_probe_sha256':sha(root / 'dm72_render_probe.py')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    sys.path.insert(0, str(source))
    io_module = importlib.import_module('dm72_io')
    archiver = importlib.import_module('archive_run')
    assert Path(io_module.__file__).resolve().parent == source
    corrected = (source / 'run.py').read_text()
    assert corrected.count(NEW_ARG) == 1
    issued = corrected.replace(NEW_ARG, 'str(runtime_evidence)')
    assert hashlib.sha256(issued.encode()).hexdigest() == OLD_SHA
    with tempfile.TemporaryDirectory(prefix='step72-launch-test-') as temporary:
        temporary = Path(temporary)
        executable = temporary / 'test_only_blender_stub.py'
        executable.write_text(STUB.replace('/__PYTHON__', sys.executable))
        executable.chmod(0o700)
        old = check(source, temporary / 'issued', issued, executable, io_module.REQUIRED, False, archiver)
        new = check(source, temporary / 'corrected', corrected, executable, io_module.REQUIRED, True, archiver)
    result = {'schema':'dancemotion.step72.launch_path_regression.v1',
              'status':'ISSUED_FAILURE_REPRODUCED_AND_CREATE_ONLY_PROBE_BOUNDARY_CORRECTED',
              'scope':__doc__, 'python':sys.version, 'issued':old, 'corrected':new,
              'implementation_sha256':{name:sha(source / name) for name in (
                  'run.py','dm72_render_probe.py','dm72_runtime.py','dm72_io.py','archive_run.py')},
              'test_script_sha256':sha(__file__),
              'native_blender_executed':False, 'hardware_graphics_tested':False,
              'torch_or_cuda_used':False, 'experiment_training_or_evaluation_executed':False,
              'remaining_validation':'Real accelerated render probe, complete capture and both learning branches remain pending on the GPU host.'}
    if args.report:
        write_json(args.report, result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
