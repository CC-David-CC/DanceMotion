"""Constructed catalog tests using the installed Step55/59 implementation.

These fixtures contain small generated PNGs and deliberately artificial labels.
They exercise source references and reader behavior, never native geometry,
physics, camera estimation, or learned pose quality. Set
DANCEMOTION_REFERENCE_PROJECT when testing outside the installed project.
"""
from __future__ import annotations

import copy
from dataclasses import fields
import hashlib
import importlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import zlib

from dm64_catalog import identity_rows, build_catalog, audit_catalog


CAMERAS = ['room_NE', 'room_NW', 'room_SW', 'room_SE']
FRAMES = [701, 749, 797]
PEOPLE = ['dancer_001', 'dancer_002', 'dancer_003']
JOINTS = ['joint_' + str(i) for i in range(32)]
PATHS = {'source': 'data/physics_step64.json',
         'annotation': 'data/capture_step64_smoke/annotations.json',
         'plan': 'data/attribution_step64/surface_plan.json',
         'measurements': 'data/attribution_step64/measurements.json'}


def png(red, green, blue):
    def chunk(kind, payload):
        return struct.pack('>I', len(payload)) + kind + payload + struct.pack('>I', zlib.crc32(kind + payload) & 0xffffffff)
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', 2, 1, 8, 2, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(b'\0' + bytes((red, green, blue)) * 2)) + chunk(b'IEND', b''))


def load_modules():
    supplied = os.environ.get('DANCEMOTION_REFERENCE_PROJECT')
    root = Path(supplied).expanduser().resolve() if supplied else Path(__file__).resolve().parents[2]
    expected = {
        'dm55_io': 'tools/observations_step55/dm55_io.py',
        'dm55_adapter': 'tools/observations_step55/dm55_adapter.py',
        'dm55_catalog': 'tools/observations_step55/dm55_catalog.py',
        'dm59_supervision': 'tools/occlusion_step59/dm59_supervision.py',
    }
    if not all((root / relative).is_file() for relative in expected.values()):
        if supplied:
            raise AssertionError('Requested reference project is missing its Step55/59 modules')
        raise unittest.SkipTest('Installed-source tests require DANCEMOTION_REFERENCE_PROJECT or the project layout')
    for directory in ('tools/observations_step55', 'tools/occlusion_step59'):
        sys.path.insert(0, str(root / directory))
    modules = {name: importlib.import_module(name) for name in expected}
    for name, module in modules.items():
        if Path(module.__file__).resolve() != root / expected[name]:
            raise AssertionError('Foreign runtime module in test: ' + name)
    return modules


def make_fixture(root, modules):
    """Artificial catalog fixture; three sample addresses, four tiny images each."""
    io = modules['dm55_io']
    recordings = {'recording_A': {'canonical_sha256': 'a' * 64, 'source_report_sha256': 'c' * 64},
                  'recording_B': {'canonical_sha256': 'b' * 64, 'source_report_sha256': 'c' * 64}}
    instances = [{'id': pid, 'recording_id': 'recording_B' if pid == 'dancer_002' else 'recording_A',
                  'source_person_id': 'source_person', 'translation_xy_m': [i, 0]}
                 for i, pid in enumerate(PEOPLE)]
    motion = {'model': 'constructed_test_only', 'recordings': recordings, 'instances': instances,
              'clock_policy': 'exact_test_timestamps', 'placement': 'declared_test_placement',
              'interaction': 'no_physics_executed'}
    source = {'fps': 100, 'stage': {'room': {'fixture': 'constructed'}, 'lighting': {'fixture': 'unchanged'}},
              'motion': motion, 'frames': []}
    for f in FRAMES:
        source['frames'].append({'frame': f, 'time_seconds': (f - 1) / 100,
            'people': [{'id': pid, 'root_position': [i, 0, 1],
                        'local_rotations': {joint: [1, 0, 0, 0] for joint in JOINTS}}
                       for i, pid in enumerate(PEOPLE)]})
    provenance = {'schema': 'dancemotion.recording_instances_provenance.v1',
                  **{key: copy.deepcopy(motion[key]) for key in ('recordings', 'instances', 'clock_policy', 'placement', 'interaction')}}
    annotations = {'fixture_origin': 'constructed_not_native', 'source_manifest': PATHS['source'],
                   'source_fps': 100, 'selected_source_frames': FRAMES[:], 'joint_names': JOINTS[:],
                   'camera_order': CAMERAS[:], 'cameras': {camera: {'test_camera': camera} for camera in CAMERAS},
                   'recording_instances': provenance, 'frames': [], 'images': []}
    for i, original in enumerate(source['frames']):
        f, t = original['frame'], original['time_seconds']
        people = [{'id': person['id'], 'canonical_state': copy.deepcopy(person),
                   'joints_world_m': {joint: [float(n), float(j), float(i)] for j, joint in enumerate(JOINTS)}}
                  for n, person in enumerate(original['people'])]
        annotations['frames'].append({'source_frame': f, 'source_sample_index': i, 'time_seconds': t,
                                      'nominal_time_seconds': t, 'people': people})
        for c, camera in enumerate(CAMERAS):
            raw = png(20 + i, 60 + c, 110)
            relative = 'renders/capture_step64_smoke/' + camera + '_' + str(f) + '.png'
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
            annotations['images'].append({'source_frame': f, 'time_seconds': t, 'camera_id': camera,
                'path': relative, 'file': {'width': 2, 'height': 1, 'sha256': hashlib.sha256(raw).hexdigest()},
                'people': [{'id': pid, 'joints': {joint: {'pixel_xy': [0.0, 0.0]} for joint in JOINTS}} for pid in PEOPLE]})
    samples = {sid: {'owner_id': owner, 'primitive': primitive, 'object_name': owner + '.' + primitive,
                      'object_part': 'body', 'local_triangle_index': index, 'vertex_indices': [0, 1, 2],
                      'barycentric': [1/3, 1/3, 1/3], 'selection_axes': [[1, 0, 0]]}
               for index, (sid, owner, primitive) in enumerate([
                   ('surface_leg', 'dancer_003', 'leg'), ('surface_torso', 'dancer_003', 'torso'),
                   ('surface_other', 'dancer_001', 'arm'), ('surface_boundary', 'dancer_002', 'foot'),
                   ('surface_unsupported', 'dancer_001', 'hand')])}
    plan = {'schema': 'dancemotion.material_surface_probe_plan.v1', 'samples': samples}
    design = {'source_frames': FRAMES[:], 'fixed_camera_order': CAMERAS[:],
              'instances': {'instances': [{'id': pid} for pid in PEOPLE]},
              'expected_counts': {'new_native_rgb_images': 12, 'joint_targets_per_world_timestamp': 96,
                                  'persistent_surface_samples': len(samples)}, 'witnesses': []}
    for sid, label in [('surface_leg', 'leg'), ('surface_torso', 'torso')]:
        required = {}
        for f in FRAMES:
            donor = 'room_SW' if sid == 'surface_torso' and f == 797 else 'room_NW'
            required[str(f)] = {
                'room_NE': {'state': 'occluded_other_dancer', 'first_owner_id': 'dancer_002'},
                'room_SE': {'state': 'occluded_other_dancer', 'first_owner_id': 'dancer_001'},
                'room_NW': {'state': 'exposed_sample' if donor == 'room_NW' or sid == 'surface_leg' else 'occluded_same_part',
                            'first_owner_id': 'dancer_003'},
                'room_SW': {'state': 'exposed_sample' if donor == 'room_SW' or sid == 'surface_leg' else 'occluded_same_part',
                            'first_owner_id': 'dancer_003'}}
        design['witnesses'].append({'label': label, 'sample_id': sid, 'material_address': copy.deepcopy(samples[sid]),
                                    'required_native_records': required})
    identities = identity_rows(source, annotations, modules)
    evidence = {}
    measurements = {'fixture_origin': 'constructed_not_native', 'samples': []}
    for frame in identities['frames']:
        f = frame['truth']['source_frame']
        document = {'schema': 'dancemotion.oracle_view_evidence.v1', 'world_sample_id': frame['world_id'],
                    'source_frame': f, 'time_seconds': frame['truth']['time_seconds'], 'views': {}}
        for view in frame['views']:
            camera = view['camera_id']
            records = {}
            for witness in design['witnesses']:
                expected = witness['required_native_records'][str(f)][camera]
                records[witness['sample_id']] = {'state': expected['state'], 'hit': {'owner_id': expected['first_owner_id']}}
            records['surface_other'] = {'state': 'exposed_sample' if camera == 'room_NE' else 'occluded_same_dancer',
                                         'hit': {'owner_id': 'dancer_001'}}
            records['surface_boundary'] = {'state': 'boundary_unresolved' if camera == 'room_NW' else 'outside_camera_domain', 'hit': None}
            records['surface_unsupported'] = {'state': 'outside_camera_domain', 'hit': None}
            document['views'][view['id']] = {'observation_id': view['observation_id'], 'camera_id': camera,
                'joint_queries': [{'person_id': pid, 'joint': joint} for pid in PEOPLE for joint in JOINTS],
                'surface_samples': records}
        relative = 'data/attribution_step64/evidence_' + format(f, '06d') + '.json'
        evidence[f] = document
        measurements['samples'].append({'source_frame': f, 'evidence_file': relative,
                                        'evidence_sha256': hashlib.sha256(io.encoded(document)).hexdigest()})
    objects = {PATHS['source']: source, PATHS['annotation']: annotations, PATHS['plan']: plan,
               PATHS['measurements']: measurements}
    for row in measurements['samples']:
        objects[row['evidence_file']] = evidence[row['source_frame']]
    for relative, value in objects.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(io.encoded(value))
    return {'source': source, 'annotations': annotations, 'plan': plan, 'design': design,
            'measurements': measurements, 'evidence': evidence, 'identities': identities}


class CatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.modules = load_modules()

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.fixture = make_fixture(self.root, self.modules)

    def build(self):
        f = self.fixture
        return build_catalog(self.root, f['source'], f['annotations'], self.modules, f['measurements'], PATHS)

    def save_evidence_change(self, frame):
        io = self.modules['dm55_io']
        row = next(row for row in self.fixture['measurements']['samples'] if row['source_frame'] == frame)
        raw = io.encoded(self.fixture['evidence'][frame])
        (self.root / row['evidence_file']).write_bytes(raw)
        row['evidence_sha256'] = hashlib.sha256(raw).hexdigest()
        (self.root / PATHS['measurements']).write_bytes(io.encoded(self.fixture['measurements']))

    def test_identities_do_not_depend_on_frame_image_or_camera_list_order(self):
        annotations = copy.deepcopy(self.fixture['annotations'])
        annotations['images'].reverse()
        annotations['frames'].reverse()
        annotations['camera_order'].reverse()
        self.assertEqual(identity_rows(self.fixture['source'], annotations, self.modules), self.fixture['identities'])

    def test_world_identity_changes_with_original_state(self):
        source = copy.deepcopy(self.fixture['source'])
        annotations = copy.deepcopy(self.fixture['annotations'])
        source['frames'][0]['people'][0]['root_position'][0] += 1
        annotations['frames'][0]['people'][0]['canonical_state'] = copy.deepcopy(source['frames'][0]['people'][0])
        changed = identity_rows(source, annotations, self.modules)
        self.assertNotEqual(changed['episode_id'], self.fixture['identities']['episode_id'])
        self.assertTrue(all(a['world_id'] != b['world_id'] for a, b in zip(changed['frames'], self.fixture['identities']['frames'])))

    def test_appearance_changes_session_but_preserves_world_identity(self):
        source = copy.deepcopy(self.fixture['source'])
        source['stage']['lighting']['fixture'] = 'different_appearance'
        changed = identity_rows(source, self.fixture['annotations'], self.modules)
        self.assertEqual(changed['episode_id'], self.fixture['identities']['episode_id'])
        self.assertNotEqual(changed['session_id'], self.fixture['identities']['session_id'])

    def test_dropped_hidden_actor_target_is_refused(self):
        annotations = copy.deepcopy(self.fixture['annotations'])
        annotations['frames'][0]['people'].pop()
        with self.assertRaisesRegex(ValueError, 'actor targets'):
            identity_rows(self.fixture['source'], annotations, self.modules)

    def test_dropped_joint_projection_is_refused(self):
        annotations = copy.deepcopy(self.fixture['annotations'])
        annotations['images'][0]['people'][-1]['joints'].pop(JOINTS[-1])
        with self.assertRaisesRegex(ValueError, 'dropped a canonical joint'):
            identity_rows(self.fixture['source'], annotations, self.modules)

    def test_duplicate_or_missing_camera_observations_are_refused(self):
        for duplicate in (False, True):
            annotations = copy.deepcopy(self.fixture['annotations'])
            if duplicate:
                annotations['images'].append(copy.deepcopy(annotations['images'][0]))
            else:
                annotations['images'].pop()
            with self.subTest(duplicate=duplicate), self.assertRaises(ValueError):
                identity_rows(self.fixture['source'], annotations, self.modules)

    def test_source_time_and_recording_provenance_cannot_be_substituted(self):
        for field in ('time', 'provenance'):
            annotations = copy.deepcopy(self.fixture['annotations'])
            if field == 'time':
                annotations['frames'][0]['time_seconds'] += .01
            else:
                annotations['recording_instances']['recordings']['recording_A']['canonical_sha256'] = 'd' * 64
            with self.subTest(field=field), self.assertRaises(ValueError):
                identity_rows(self.fixture['source'], annotations, self.modules)

    def test_passed_metadata_must_match_written_annotations(self):
        self.fixture['annotations']['fixture_origin'] = 'changed_after_publication'
        with self.assertRaisesRegex(ValueError, 'saved bytes'):
            self.build()

    def test_evidence_from_another_world_is_refused(self):
        self.fixture['evidence'][701]['world_sample_id'] = self.fixture['evidence'][749]['world_sample_id']
        self.save_evidence_change(701)
        with self.assertRaisesRegex(ValueError, 'different world sample'):
            self.build()

    def test_evidence_observation_substitution_is_refused(self):
        rows = list(self.fixture['evidence'][701]['views'].values())
        rows[0]['observation_id'] = rows[1]['observation_id']
        self.save_evidence_change(701)
        with self.assertRaisesRegex(ValueError, 'identity was substituted'):
            self.build()

    def test_evidence_bytes_must_match_measurement_hash(self):
        row = self.fixture['measurements']['samples'][0]
        path = self.root / row['evidence_file']
        path.write_bytes(path.read_bytes() + b' ')
        with self.assertRaisesRegex(ValueError, 'artifact bytes changed'):
            self.build()

    def test_missing_material_measurement_is_refused(self):
        row = next(iter(self.fixture['evidence'][701]['views'].values()))
        row['surface_samples'].pop('surface_unsupported')
        self.save_evidence_change(701)
        with self.assertRaisesRegex(ValueError, 'Incomplete per-view'):
            self.build()

    def test_only_declared_sensor_fields_reach_inputs(self):
        catalog, store, supervisor = self.build()
        oid = next(iter(catalog.by_id))
        row = catalog.by_id[oid]
        self.assertEqual(set(row), {'id', 'stream_id', 'timestamp_s', 'width', 'height', 'image_asset_id'})
        value = catalog.inputs(store, [oid])[0]
        self.assertEqual({field.name for field in fields(value)},
                         {'observation_token', 'stream_token', 'timestamp_s', 'width', 'height', 'png_bytes'})
        self.assertIsInstance(value.png_bytes, bytes)
        self.assertEqual(len(supervisor.target(oid)['complete_pose']), 3)
        self.assertFalse(catalog.observations['input_profile']['calibration_in_model_inputs'])

    def test_all_subsets_have_exact_provenance_and_preserve_complete_targets(self):
        catalog, store, supervisor = self.build()
        report = audit_catalog(catalog, store, supervisor, self.fixture['design'])
        self.assertEqual(report['status'], 'THREE_PERSON_CATALOG_COVERAGE_VERIFIED')
        self.assertEqual((report['frame_count'], report['observation_count'], report['subset_count']), (3, 12, 48))
        self.assertEqual(report['permutations_checked'], 195)
        for frame in report['frames']:
            self.assertEqual(frame['joint_target_count'], 96)
            self.assertEqual(frame['complete_person_ids'], PEOPLE)
            rows = {tuple(row['selected_camera_ids']): row for row in frame['subsets']}
            self.assertEqual(len(rows), 16)
            self.assertEqual(rows[()]['input_payloads'], [])
            self.assertEqual(set(rows[()]['coverage']['unsupported_sample_ids']), set(self.fixture['plan']['samples']))
            self.assertEqual(rows[('room_NE', 'room_SE')]['locked_sample_contributors']['surface_leg'], [])
            combined = rows[('room_NE', 'room_NW')]
            self.assertEqual(len(combined['locked_sample_contributors']['surface_leg']), 1)
            contributor = combined['locked_sample_contributors']['surface_leg'][0]
            self.assertEqual(catalog.supervised(contributor)['view']['source_camera_id'], 'room_NW')
            self.assertIn('surface_boundary', combined['coverage']['boundary_unresolved_sample_ids'])
            for row in frame['subsets']:
                self.assertEqual(row['complete_pose_sha256'], frame['complete_pose_sha256'])
                self.assertEqual(row['complete_person_ids'], PEOPLE)
            blocked = {row['camera_id']: row for row in frame['locked_per_camera_records'] if row['sample_id'] == 'surface_leg'}
            self.assertEqual(blocked['room_NE']['first_owner_id'], 'dancer_002')
            self.assertEqual(blocked['room_SE']['first_owner_id'], 'dancer_001')
        self.assertTrue(all(row['rejected'] for row in report['rejected_invalid_selections']))
        json.dumps(report, allow_nan=False)

    def test_returned_target_mutation_does_not_modify_authoritative_truth(self):
        catalog, store, supervisor = self.build()
        oid = next(iter(catalog.by_id))
        original = supervisor.target(oid)
        modified = supervisor.target(oid)
        modified['complete_pose'][0]['joints_world_m'][JOINTS[0]][0] = 999999
        self.assertEqual(supervisor.target(oid), original)
        exposed = catalog.supervised(oid)
        exposed['view']['source_camera_id'] = 'invented_camera'
        self.assertNotEqual(catalog.supervised(oid)['view']['source_camera_id'], 'invented_camera')

    def test_related_performances_cannot_cross_dataset_splits(self):
        catalog, _, _ = self.build()
        assignments = {oid: 'train' for oid in catalog.by_id}
        self.modules['dm55_catalog'].validate_splits(catalog, assignments)
        assignments[next(iter(assignments))] = 'test'
        with self.assertRaisesRegex(ValueError, 'lineage crosses'):
            self.modules['dm55_catalog'].validate_splits(catalog, assignments)
        tokens = next(iter(catalog.supervision['episodes'].values()))['lineage_tokens']
        self.assertEqual(len([token for token in tokens if token.startswith('experiment:')]), 1)
        self.assertEqual(len([token for token in tokens if token.startswith('recording:')]), 2)

    def test_locked_native_first_owner_cannot_be_relabelled(self):
        row = next(row for row in self.fixture['evidence'][701]['views'].values() if row['camera_id'] == 'room_NE')
        row['surface_samples']['surface_leg']['hit']['owner_id'] = 'dancer_001'
        self.save_evidence_change(701)
        catalog, store, supervisor = self.build()
        with self.assertRaisesRegex(ValueError, 'Locked native witness'):
            audit_catalog(catalog, store, supervisor, self.fixture['design'])

    def test_locked_material_address_cannot_be_substituted(self):
        catalog, store, supervisor = self.build()
        design = copy.deepcopy(self.fixture['design'])
        design['witnesses'][0]['material_address']['vertex_indices'] = [1, 2, 3]
        with self.assertRaisesRegex(ValueError, 'witness address changed'):
            audit_catalog(catalog, store, supervisor, design)

    def test_later_image_change_is_detected_before_audit(self):
        catalog, store, supervisor = self.build()
        image = self.root / self.fixture['annotations']['images'][0]['path']
        image.write_bytes(png(255, 255, 255))
        with self.assertRaisesRegex(ValueError, 'Input bytes changed'):
            audit_catalog(catalog, store, supervisor, self.fixture['design'])

    def test_unknown_exposure_state_cannot_silently_become_unsupported(self):
        row = next(iter(self.fixture['evidence'][701]['views'].values()))
        row['surface_samples']['surface_unsupported']['state'] = 'made_up_state'
        self.save_evidence_change(701)
        catalog, store, supervisor = self.build()
        with self.assertRaisesRegex(ValueError, 'Unknown sample exposure state'):
            audit_catalog(catalog, store, supervisor, self.fixture['design'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
