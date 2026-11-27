"""Constructed contract tests; these do not render or establish native evidence.

Run from this package with ``python3 -B -m unittest -v test_measurements``.
The fixtures exercise complete ten-person target inventories and failure
boundaries. Their small placeholder snapshots are deliberately not Blender
mesh evidence, and no experiment report is produced.
"""
from __future__ import annotations

from collections import Counter
import copy
from pathlib import Path
import tempfile
import unittest

import dm65_verify as verify
from dm65_common import (BLEND, CAMERA, FIXED, FIXED_ANNOTATION, FIXED_SCHEDULE,
                         FRAMES, INSPECTION, MOVING_ANNOTATION, MOVING_SCHEDULE,
                         REQUEST, SOURCE, WORK, design, encoded, recheck, sha)


def captured_frame():
    """Minimal, explicitly constructed witness contract; no native assertions."""
    signatures = {name: {'constructed_camera': name} for name in (*FIXED, 'inspection_camera')}
    snapshot = {'sha256': 'a' * 64, 'cameras': signatures,
                'constructed_test_only': 'This is not an evaluated scene snapshot.'}
    material = {'fingerprint': {'constructed_material': 'opaque'}}
    frame = {'world_id': 'constructed-world',
             'truth': {'source_frame': FRAMES[0], 'time_seconds': 7.0, 'people': []}, 'views': []}
    for index, camera in enumerate((*FIXED, CAMERA)):
        signature = signatures.get(camera, {'constructed_camera': camera})
        witness = {'source_frame': FRAMES[0], 'active_camera': camera,
                   'camera_signature': copy.deepcopy(signature),
                   'scene_snapshot_before': snapshot['sha256'],
                   'scene_snapshot_after': snapshot['sha256']}
        if camera == CAMERA:
            # The full moving-capture snapshot contains the declared added
            # camera; only original_snapshot is comparable to the saved scene.
            witness.update({'scene_snapshot_before': 'b' * 64, 'scene_snapshot_after': 'b' * 64,
                            'original_snapshot_before': copy.deepcopy(snapshot),
                            'original_snapshot_after': copy.deepcopy(snapshot),
                            'materials_before': copy.deepcopy(material['fingerprint']),
                            'materials_after': copy.deepcopy(material['fingerprint'])})
        frame['views'].append({'id': 'view-' + str(index), 'observation_id': 'observation-' + str(index),
                               'camera_id': camera, 'camera': {'native_signature': copy.deepcopy(signature)},
                               'image': {'native_witness': witness}})
    return frame, snapshot, material


def measurements():
    """Complete target/material address coverage, with invented test outcomes."""
    frame, _, _ = captured_frame()
    frame['truth']['people'] = [
        {'id': f'dancer_{person:03d}', 'joints_world_m': {f'joint_{joint:02d}': [0., 0., 0.]
                                                      for joint in range(32)}}
        for person in range(1, 11)]
    plan = {'samples': {f'sample-{person:03d}-{point:03d}': {'owner_id': f'dancer_{person:03d}'}
                        for person in range(1, 11) for point in range(414)}}
    states = ('exposed_sample', 'occluded_same_part', 'outside_camera_domain')
    record = {'world_sample_id': frame['world_id'], 'source_frame': FRAMES[0], 'time_seconds': 7.0,
              'views': {}}
    for index, view in enumerate(frame['views']):
        record['views'][view['id']] = {
            'camera_id': view['camera_id'], 'observation_id': view['observation_id'],
            'joint_queries': [{'person_id': person['id'], 'joint': joint,
                               'surface': {'classification': 'same_dancer'}}
                              for person in frame['truth']['people'] for joint in person['joints_world_m']],
            'surface_samples': {sid: {'state': states[index % len(states)]} for sid in plan['samples']}}
    return frame, record, plan, states


class CaptureGeometryTests(unittest.TestCase):
    def setUp(self):
        self.frame, self.snapshot, self.material = captured_frame()

    def test_fixed_and_original_moving_snapshots_share_exact_mesh(self):
        # Full-scene hashes differ because the moving capture adds a camera.
        self.assertNotEqual(self.frame['views'][-1]['image']['native_witness']['scene_snapshot_before'],
                            self.snapshot['sha256'])
        verify.check_capture_geometry(self.frame, self.snapshot, self.material)

    def test_changed_fixed_snapshot_is_rejected(self):
        self.frame['views'][0]['image']['native_witness']['scene_snapshot_after'] = 'c' * 64
        with self.assertRaisesRegex(ValueError, 'fixed RGB geometry'):
            verify.check_capture_geometry(self.frame, self.snapshot, self.material)

    def test_changed_original_moving_geometry_is_rejected(self):
        self.frame['views'][-1]['image']['native_witness']['original_snapshot_after']['sha256'] = 'c' * 64
        with self.assertRaisesRegex(ValueError, 'moving RGB geometry'):
            verify.check_capture_geometry(self.frame, self.snapshot, self.material)

    def test_changed_moving_material_is_rejected(self):
        self.frame['views'][-1]['image']['native_witness']['materials_after'] = {'changed': True}
        with self.assertRaisesRegex(ValueError, 'materials differ'):
            verify.check_capture_geometry(self.frame, self.snapshot, self.material)

    def test_substituted_camera_calibration_is_rejected(self):
        self.frame['views'][-1]['camera']['native_signature'] = {'constructed_camera': 'another-camera'}
        with self.assertRaisesRegex(ValueError, 'captured native camera'):
            verify.check_capture_geometry(self.frame, self.snapshot, self.material)

    def test_missing_or_duplicate_view_is_rejected(self):
        for action in ('missing', 'duplicate'):
            frame = copy.deepcopy(self.frame)
            if action == 'missing':
                frame['views'].pop()
            else:
                frame['views'][-1] = copy.deepcopy(frame['views'][0])
            with self.subTest(action=action), self.assertRaisesRegex(ValueError, 'camera inventory'):
                verify.check_capture_geometry(frame, self.snapshot, self.material)

    def test_recreated_measurement_camera_is_rejected(self):
        self.snapshot['cameras'][CAMERA] = {'constructed_camera': CAMERA}
        with self.assertRaisesRegex(ValueError, 'without adding another camera'):
            verify.check_capture_geometry(self.frame, self.snapshot, self.material)

    def test_capture_source_frame_substitution_is_rejected(self):
        self.frame['views'][-1]['image']['native_witness']['source_frame'] = FRAMES[1]
        with self.assertRaisesRegex(ValueError, 'sample identity'):
            verify.check_capture_geometry(self.frame, self.snapshot, self.material)

    def test_inherited_checker_receives_original_snapshot_and_material(self):
        original = copy.deepcopy(self.frame)
        adapted = verify.frame_native_reference(self.frame)
        self.assertEqual(adapted['native'], {'original_snapshot': self.snapshot,
                                           'materials': self.material['fingerprint']})
        self.assertEqual(self.frame, original)
        for key in original:
            self.assertEqual(adapted[key], original[key])


class MeasurementBindingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='dm65-measurement-test-')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        paths = (SOURCE, INSPECTION, BLEND, FIXED_SCHEDULE, MOVING_SCHEDULE, REQUEST, WORK + '/plan.json')
        for relative in paths:
            target = self.root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(encoded({'constructed_test_path': relative}))
        shared = {relative: sha(self.root / relative) for relative in (SOURCE, INSPECTION, BLEND)}
        fixed = {'input_sha256': {**shared, FIXED_SCHEDULE: sha(self.root / FIXED_SCHEDULE)}}
        self._save(FIXED_ANNOTATION, fixed)
        moving = {'input_sha256': {**shared,
                                  MOVING_SCHEDULE: sha(self.root / MOVING_SCHEDULE),
                                  REQUEST: sha(self.root / REQUEST),
                                  FIXED_ANNOTATION: sha(self.root / FIXED_ANNOTATION)}}
        self._save(MOVING_ANNOTATION, moving)
        self.captures = [{'annotation_path': FIXED_ANNOTATION, 'annotations': fixed},
                         {'annotation_path': MOVING_ANNOTATION, 'annotations': moving}]

    def _save(self, relative, value):
        target = self.root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(encoded(value))

    def _save_moving(self):
        self._save(MOVING_ANNOTATION, self.captures[1]['annotations'])

    def test_bindings_include_original_inputs_two_annotations_and_plan(self):
        bound = verify.measurement_input_bindings(self.root, self.captures)
        self.assertEqual(set(bound), {SOURCE, INSPECTION, BLEND, FIXED_SCHEDULE, MOVING_SCHEDULE,
                                      REQUEST, FIXED_ANNOTATION, MOVING_ANNOTATION, WORK + '/plan.json'})
        recheck(self.root, bound)

    def test_conflicting_shared_source_hash_is_rejected(self):
        self.captures[1]['annotations']['input_sha256'][SOURCE] = 'c' * 64
        self._save_moving()
        with self.assertRaisesRegex(ValueError, 'Conflicting capture input'):
            verify.measurement_input_bindings(self.root, self.captures)

    def test_detached_fixed_baseline_is_rejected(self):
        self.captures[1]['annotations']['input_sha256'][FIXED_ANNOTATION] = 'c' * 64
        self._save_moving()
        with self.assertRaisesRegex(ValueError, 'Conflicting capture input'):
            verify.measurement_input_bindings(self.root, self.captures)

    def test_unsaved_annotation_substitution_is_rejected(self):
        self.captures[1]['annotations']['invented'] = True
        with self.assertRaisesRegex(ValueError, 'saved bytes'):
            verify.measurement_input_bindings(self.root, self.captures)

    def test_omitted_native_input_is_rejected(self):
        del self.captures[1]['annotations']['input_sha256'][REQUEST]
        self._save_moving()
        with self.assertRaisesRegex(ValueError, 'Missing native measurement input'):
            verify.measurement_input_bindings(self.root, self.captures)

    def test_reordered_capture_partition_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'capture partition'):
            verify.measurement_input_bindings(self.root, self.captures[::-1])

    def test_later_source_mutation_fails_existing_hash_recheck(self):
        bound = verify.measurement_input_bindings(self.root, self.captures)
        self._save(SOURCE, {'constructed_test_changed': True})
        with self.assertRaisesRegex(ValueError, 'Input changed'):
            recheck(self.root, bound)


class CompleteInventoryTests(unittest.TestCase):
    def setUp(self):
        self.frame, self.record, self.plan, self.states = measurements()

    def count(self):
        return verify.record_counts(self.frame, self.record, self.plan, self.states)

    def test_all_ten_people_and_five_views_are_counted(self):
        joints, surfaces = self.count()
        self.assertEqual(joints, Counter({'same_dancer': 1600}))
        self.assertEqual(sum(surfaces.values()), 20700)
        self.assertEqual(surfaces, Counter({'exposed_sample': 8280, 'occluded_same_part': 8280,
                                           'outside_camera_domain': 4140}))

    def test_missing_or_duplicate_joint_rejected_at_equal_or_reduced_count(self):
        view = next(iter(self.record['views'].values()))
        view['joint_queries'][-1] = copy.deepcopy(view['joint_queries'][0])
        with self.assertRaisesRegex(ValueError, 'dropped or duplicated'):
            self.count()
        view['joint_queries'].pop()
        with self.assertRaisesRegex(ValueError, 'dropped or duplicated'):
            self.count()

    def test_missing_persistent_material_address_is_rejected(self):
        next(iter(self.record['views'].values()))['surface_samples'].pop(next(iter(self.plan['samples'])))
        with self.assertRaisesRegex(ValueError, 'material sample inventory'):
            self.count()

    def test_unknown_surface_outcome_is_rejected(self):
        next(iter(next(iter(self.record['views'].values()))['surface_samples'].values()))['state'] = 'made_up_visibility'
        with self.assertRaisesRegex(ValueError, 'Unknown measured surface state'):
            self.count()

    def test_evidence_cannot_change_world_clock(self):
        self.record['time_seconds'] = 7.24
        with self.assertRaisesRegex(ValueError, 'world/time'):
            self.count()

    def test_evidence_cannot_change_camera_identity(self):
        next(iter(self.record['views'].values()))['camera_id'] = 'invented-camera'
        with self.assertRaisesRegex(ValueError, 'observation/camera'):
            self.count()

    def test_missing_view_is_rejected(self):
        self.record['views'].pop(next(iter(self.record['views'])))
        with self.assertRaisesRegex(ValueError, 'view inventory'):
            self.count()


class FrozenScopeTests(unittest.TestCase):
    def test_domains_retain_fixed_framing_and_accept_each_measured_moving_relation(self):
        experiment = design()
        domains = {camera: {'schema': 'dancemotion.actor_frustum_measurement.v1',
                            'relation': 'full', 'body_geometry_in_view': True,
                            'actors': {actor: {'relation': 'full'} for actor in experiment['actor_ids']}}
                   for camera in experiment['camera_order']}
        for relation in ('full', 'partial', 'outside', 'boundary_only'):
            measured = copy.deepcopy(domains)
            measured[CAMERA]['relation'] = 'partial' if relation == 'boundary_only' else relation
            measured[CAMERA]['body_geometry_in_view'] = relation != 'outside'
            for actor in measured[CAMERA]['actors'].values():
                actor['relation'] = relation
            with self.subTest(accepted_moving_relation=relation):
                verify.check_camera_domains(measured, experiment)
        for error in ('missing_camera', 'missing_actor', 'fixed_partial', 'fixed_empty', 'unknown_relation'):
            measured = copy.deepcopy(domains)
            if error == 'missing_camera':
                measured.pop(CAMERA)
            elif error == 'missing_actor':
                measured[CAMERA]['actors'].pop(experiment['actor_ids'][-1])
            elif error == 'fixed_partial':
                measured[FIXED[0]]['actors'][experiment['actor_ids'][-1]]['relation'] = 'partial'
            elif error == 'fixed_empty':
                measured[FIXED[0]]['body_geometry_in_view'] = False
            else:
                measured[CAMERA]['actors'][experiment['actor_ids'][-1]]['relation'] = 'invented'
            with self.subTest(rejected=error), self.assertRaises(ValueError):
                verify.check_camera_domains(measured, experiment)

    def test_original_clock_and_complete_ten_person_sample_scope(self):
        actors = design()['actor_ids']
        source = {'fps': 100, 'frames': [{'frame': f, 'people': [{'id': pid} for pid in actors]}
                                        for f in range(1, 1402)]}
        self.assertEqual(verify.scope(source), design())
        source['frames'][FRAMES[-1] - 1]['people'].pop()
        with self.assertRaisesRegex(ValueError, 'complete ten-person identity'):
            verify.scope(source)

    def test_time_resampled_source_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'clock or full clip'):
            verify.scope({'fps': 25, 'frames': [None] * 1401})


if __name__ == '__main__':
    unittest.main()
