"""Actual Step67 image-witness binding tests; no new native mesh execution."""
from __future__ import annotations

import argparse
import copy
import io
import json
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--package', type=Path, default=HERE.parent / 'step68_package')
parser.add_argument('--project', type=Path, default=HERE.parent / 'step68_test_project')
parser.add_argument('--module-directory', type=Path, default=HERE)
parser.add_argument('--output', type=Path)
ARGS, _ = parser.parse_known_args()
PACKAGE, PROJECT, MODULES = (p.resolve() for p in (ARGS.package, ARGS.project, ARGS.module_directory))
if ARGS.output is not None:
    raw = ARGS.output.expanduser()
    ARGS.output = raw.resolve()
    if raw.is_symlink() or ARGS.output.exists() or ARGS.output.is_relative_to(PACKAGE) or ARGS.output.is_relative_to(PROJECT):
        parser.error('--output must be a new ordinary path outside package and reference project')
sys.path.insert(0, str(PACKAGE))
sys.path.insert(0, str(MODULES))
import dm68_common as common
import dm68_verify as checked

RUNTIME = common.bind_modules(PROJECT)
CASES = []
for name in common.CASE_NAMES:
    case = common.case_spec(PROJECT, name)
    source = common.read(PROJECT, case['source'])
    captures = [{'annotation_path': case[part + '_annotation'],
                 'annotations': common.read(PROJECT, case[part + '_annotation'])} for part in ('fixed', 'moving')]
    rows = RUNTIME['dm65_catalog'].identity_rows(source, captures, RUNTIME)
    CASES.append((case, source, rows))


class NativeWitnessBinding(unittest.TestCase):
    def fixture(self):
        case, source, joined = copy.deepcopy(CASES[0])
        frame = joined['frames'][1]
        moving = next(view for view in frame['views'] if view['camera_id'] == common.MOVING)
        witness = moving['image']['native_witness']
        return case, source, frame, witness['original_snapshot_before'], {'fingerprint': witness['materials_before']}

    def test_all_sixty_actual_image_witnesses_bind_to_original_snapshots(self):
        for case, source, joined in CASES:
            budget = checked.measurement_counts(case, source)
            self.assertEqual(budget['joint_queries'], 960)
            self.assertEqual(budget['surface_queries'], 12420)
            self.assertNotIn('camera_subset_checks', budget)
            for frame in joined['frames']:
                adapted = checked.frame_native_reference(frame)
                native = adapted['native']
                checked.check_capture_geometry(frame, native['original_snapshot'],
                                               {'fingerprint': native['materials']}, case)

    def test_changed_fixed_geometry_witness_is_rejected(self):
        case, _, frame, snapshot, material = self.fixture()
        fixed = next(v for v in frame['views'] if v['camera_id'] in common.FIXED)
        fixed['image']['native_witness']['scene_snapshot_before'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'original fixed RGB geometry'):
            checked.check_capture_geometry(frame, snapshot, material, case)

    def test_changed_fixed_camera_even_with_changed_image_witness_is_rejected(self):
        case, _, frame, snapshot, material = self.fixture()
        fixed = next(v for v in frame['views'] if v['camera_id'] in common.FIXED)
        changed = copy.deepcopy(fixed['camera']['native_signature'])
        changed['matrix_world'][0][3] += .01
        fixed['camera']['native_signature'] = changed
        fixed['image']['native_witness']['camera_signature'] = copy.deepcopy(changed)
        with self.assertRaisesRegex(ValueError, 'fixed-camera calibration changed'):
            checked.check_capture_geometry(frame, snapshot, material, case)

    def test_changed_moving_native_calibration_is_rejected(self):
        case, _, frame, snapshot, material = self.fixture()
        moving = next(v for v in frame['views'] if v['camera_id'] == common.MOVING)
        moving['camera']['native_signature']['matrix_world'][0][3] += .01
        with self.assertRaisesRegex(ValueError, 'captured native calibration'):
            checked.check_capture_geometry(frame, snapshot, material, case)

    def test_moving_original_scene_substitution_is_rejected(self):
        case, _, frame, snapshot, material = self.fixture()
        moving = next(v for v in frame['views'] if v['camera_id'] == common.MOVING)
        moving['image']['native_witness']['original_snapshot_after']['sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'original moving RGB geometry'):
            checked.check_capture_geometry(frame, snapshot, material, case)

    def test_moving_material_change_is_rejected(self):
        case, _, frame, snapshot, material = self.fixture()
        material = copy.deepcopy(material)
        material['fingerprint']['sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'materials differ'):
            checked.check_capture_geometry(frame, snapshot, material, case)

    def test_cross_time_image_substitution_is_rejected(self):
        case, _, frame, snapshot, material = self.fixture()
        frame['views'][0]['image'] = copy.deepcopy(CASES[0][2]['frames'][2]['views'][0]['image'])
        with self.assertRaisesRegex(ValueError, 'sample identity changed'):
            checked.check_capture_geometry(frame, snapshot, material, case)

    def test_added_camera_in_copied_original_snapshot_is_rejected(self):
        case, _, frame, snapshot, material = self.fixture()
        snapshot['cameras'][common.MOVING] = copy.deepcopy(next(iter(snapshot['cameras'].values())))
        with self.assertRaisesRegex(ValueError, 'without adding a moving-camera'):
            checked.check_capture_geometry(frame, snapshot, material, case)

    def test_wrong_timestamp_or_dropped_camera_cannot_reduce_budget(self):
        case, source, frame, snapshot, material = self.fixture()
        case['timestamps_seconds'][1] += .001
        with self.assertRaisesRegex(ValueError, 'selected timestamps changed'):
            checked.measurement_counts(case, source)
        case, _, frame, snapshot, material = self.fixture()
        frame['views'].pop()
        with self.assertRaisesRegex(ValueError, 'camera observation inventory'):
            checked.check_capture_geometry(frame, snapshot, material, case)


def main():
    source_files = {str(MODULES / name): common.sha(MODULES / name)
                    for name in ('dm68_native.py', 'dm68_verify.py')}
    source_files.update({str(PACKAGE / name): common.sha(PACKAGE / name)
                        for name in ('dm68_common.py', 'dm68_io.py', 'checkpoint.json', 'design.json')})
    input_hashes = {case[key]: common.sha(PROJECT / case[key]) for case, _, _ in CASES
                    for key in ('source', 'fixed_annotation', 'moving_annotation')}
    log = io.StringIO()
    result = unittest.TextTestRunner(stream=log, verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(NativeWitnessBinding))
    unchanged = all(common.sha(Path(path)) == h for path, h in source_files.items())
    unchanged &= all(common.sha(PROJECT / path) == h for path, h in input_hashes.items())
    report = {'schema': 'dancemotion.step68.actual_image_witness_binding_tests.v1',
        'passed': result.wasSuccessful() and unchanged, 'tests_run': result.testsRun,
        'errors': len(result.errors), 'failures': len(result.failures),
        'tested_source_sha256': source_files, 'input_sha256': input_hashes,
        'test_program_sha256': common.sha(Path(__file__)), 'inputs_and_tested_sources_unchanged': unchanged,
        'actual_original_frames': 12, 'actual_original_image_witnesses': 60,
        'native_measurement_verified': False, 'native_steps': 0, 'new_renders': 0,
        'scope': 'Actual original Step67 image/snapshot/material/camera/clock binding and intentional in-memory corruption rejection. No new mesh extraction, ray evidence, or native execution is claimed.',
        'log': log.getvalue()}
    print(log.getvalue(), end='')
    if ARGS.output:
        with ARGS.output.open('xb') as stream:
            stream.write(common.encoded(report))
        print('STEP68_IMAGE_WITNESS_TEST_REPORT', ARGS.output)
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
