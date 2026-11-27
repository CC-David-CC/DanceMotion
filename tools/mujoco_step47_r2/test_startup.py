#!/usr/bin/env python3
"""Fresh-interpreter shared-module binding tests; no MuJoCo or simulation.

The original observer tests did not call fall_study.bind_shared from a cold
process. Exercise that boundary against the real installed source graph, not a
stand-in loader or an interpreter pre-populated by other test modules.
"""
from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path
import unittest

PARSER = argparse.ArgumentParser(description=__doc__)
PARSER.add_argument('--project', default='.')
ARGS, _ = PARSER.parse_known_args()
ROOT = Path(ARGS.project).resolve()
HERE = Path(__file__).resolve().parent

CHILD = r'''
import importlib.abc
import sys
from pathlib import Path
from types import ModuleType

sys.dont_write_bytecode = True
root, package = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
mode = sys.argv[3]
assert not any(name in sys.modules for name in
               ('fall_study', 'lower_study', 'lower_reference', 'joint_timeline'))

class NoEngine(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'mujoco' or fullname.startswith('mujoco.'):
            raise AssertionError('Startup check must not import the native engine')
        return None

sys.meta_path.insert(0, NoEngine())
sys.path.insert(0, str(package))
import fall_study as study
study.package_check()
if mode.startswith('foreign:'):
    name = mode.split(':', 1)[1]
    foreign = ModuleType(name)
    foreign.__file__ = str(root / 'not-the-bound-source' / (name + '.py'))
    sys.modules[name] = foreign
    try:
        study.bind_shared(root)
    except ValueError as error:
        assert 'Conflicting' in str(error) and name in str(error), str(error)
        print('FOREIGN_MODULE_REJECTED', name)
    else:
        raise AssertionError('Conflicting source was accepted: ' + name)
else:
    lower, reference, metrics, shared = study.bind_shared(root)
    combined, timeline, scorer, torso, previous, underlying = shared
    expected = {
        'lower_study': root / 'tools/mujoco_step46/lower_study.py',
        'lower_reference': root / 'tools/mujoco_step46/lower_reference.py',
        'lower_metrics': root / 'tools/mujoco_step46/lower_metrics.py',
        'joint_timeline': root / 'tools/mujoco_step44/joint_timeline.py',
        'timeline_metrics': root / 'tools/mujoco_step44/timeline_metrics.py',
    }
    for name, path in expected.items():
        assert Path(sys.modules[name].__file__).resolve() == path, name
    assert reference.jt is timeline and metrics.jt is timeline
    assert reference.recipe()['duration_s'] == study.DURATION == 12.0
    assert 'mujoco' not in sys.modules
    if mode == 'repeat':
        again = study.bind_shared(root)
        assert all(a is b for a, b in zip((lower, reference, metrics), again[:3]))
        assert again[3][1] is timeline
    print('REAL_SHARED_BINDING_VERIFIED', mode, 'native_engine_loaded=False')
'''


class ColdStartupTests(unittest.TestCase):
    def run_child(self, mode: str) -> str:
        result = subprocess.run(
            [sys.executable, '-I', '-B', '-c', CHILD, str(ROOT), str(HERE), mode],
            cwd=str(ROOT), text=True, capture_output=True, timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result.stdout

    def test_real_shared_graph_from_clean_interpreter(self):
        self.assertIn('REAL_SHARED_BINDING_VERIFIED clean', self.run_child('clean'))

    def test_repeated_binding_reuses_the_same_modules(self):
        self.assertIn('REAL_SHARED_BINDING_VERIFIED repeat', self.run_child('repeat'))

    def test_conflicting_lower_study_is_rejected(self):
        self.assertIn('FOREIGN_MODULE_REJECTED lower_study', self.run_child('foreign:lower_study'))

    def test_conflicting_lower_reference_is_rejected(self):
        self.assertIn('FOREIGN_MODULE_REJECTED lower_reference', self.run_child('foreign:lower_reference'))

    def test_conflicting_lower_metrics_is_rejected(self):
        self.assertIn('FOREIGN_MODULE_REJECTED lower_metrics', self.run_child('foreign:lower_metrics'))

    def test_conflicting_timeline_is_rejected(self):
        self.assertIn('FOREIGN_MODULE_REJECTED joint_timeline', self.run_child('foreign:joint_timeline'))


if __name__ == '__main__':
    print('Real installed imports in isolated subprocesses; no native engine, stepping, or output publication.', flush=True)
    unittest.main(argv=[sys.argv[0]], verbosity=2)
