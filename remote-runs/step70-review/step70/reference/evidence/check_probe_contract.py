#!/usr/bin/env python3
"""Exercise the real probe's CPU/CUDA branches with explicit dependency fixtures."""
from pathlib import Path
from types import SimpleNamespace
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent / 'step69_package'
sys.path.insert(0, str(PACKAGE))
import run
import dm69_io


calls = []


def unavailable():
    calls.append('cuda.is_available')
    return False


def unexpected(*args, **kwargs):
    raise AssertionError('Device probing went beyond the declared branch')


torch = SimpleNamespace(__version__='explicit-fixture', version=SimpleNamespace(cuda='explicit-fixture'),
                        cuda=SimpleNamespace(is_available=unavailable, device_count=unexpected,
                                             get_device_properties=unexpected))
modules = {'numpy': SimpleNamespace(__version__='explicit-fixture'),
           'PIL': SimpleNamespace(__version__='explicit-fixture'), 'torch': torch}
original = run.importlib.import_module
try:
    run.importlib.import_module = lambda name: modules[name]
    cpu = run.probe_environment('cpu')
    assert cpu['ready'] is True and cpu['requested_device'] == 'cpu'
    assert cpu['device'] == {'type': 'cpu', 'explicitly_requested': True} and calls == []
    cuda = run.probe_environment('cuda:0')
    assert cuda['ready'] is False and cuda['requested_device'] == 'cuda:0' and cuda['device'] is None
    assert calls == ['cuda.is_available'] and 'no CPU fallback' in cuda['blocked_reasons'][0]
finally:
    run.importlib.import_module = original

report = {
    'schema': 'dancemotion.step69.probe_contract_tests.v1', 'status': 'STEP69_PROBE_CONTRACT_CHECKED',
    'run_py_sha256': dm69_io.sha(PACKAGE / 'run.py'), 'test_script_sha256': dm69_io.sha(Path(__file__)),
    'cpu_explicit_selection_preserved': True, 'cpu_mode_cuda_method_calls': 0,
    'unavailable_cuda_stays_blocked_without_cpu_fallback': True,
    'scope': 'The production probe function was exercised with explicit dependency objects. No real dependency, device, tensor, model or training execution is claimed.',
}
destination = HERE / 'probe_contract_checks.json'
dm69_io.publish(destination, report)
print(report['status'] + ' ' + str(destination))
