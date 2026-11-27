"""Constructed reference/reader tests using the real installed scientific APIs.

Tiny RGB PNGs and artificial labels test joins and delivery, not native geometry.
Set DANCEMOTION_REFERENCE_PROJECT when running outside the installed project.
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

from dm65_catalog import identity_rows, build_catalog, audit_catalog

FRAMES = [701, 725, 749, 773, 797]
CAMERAS = ['room_NE', 'room_NW', 'room_SW', 'room_SE', 'camera_occlusion_001']
ACTORS = [f'dancer_{i:03d}' for i in range(1, 11)]
JOINTS = [f'joint_{i:02d}' for i in range(32)]
PATHS = {'source': 'data/physics_step52_ten.json', 'plan': 'data/crowd_step65/surface_plan.json',
         'measurements': 'data/crowd_step65/measurements.json'}


def load_modules():
    supplied = os.environ.get('DANCEMOTION_REFERENCE_PROJECT')
    root = Path(supplied).expanduser().resolve() if supplied else Path(__file__).resolve().parents[2]
    expected = {'dm55_io': 'tools/observations_step55/dm55_io.py',
                'dm55_adapter': 'tools/observations_step55/dm55_adapter.py',
                'dm55_catalog': 'tools/observations_step55/dm55_catalog.py',
                'dm56_temporal': 'tools/observations_step56/dm56_temporal.py',
                'dm59_measure': 'tools/occlusion_step59/dm59_measure.py',
                'dm59_supervision': 'tools/occlusion_step59/dm59_supervision.py',
                'capture_core': 'tools/capture_step40/capture_core.py',
                'capture_cameras': 'tools/capture_step40/capture_cameras.py'}
    if not all((root / path).is_file() for path in expected.values()):
        if supplied: raise AssertionError('Requested runtime fixture is incomplete')
        raise unittest.SkipTest('Installed-source tests require the project layout or DANCEMOTION_REFERENCE_PROJECT')
    for directory in ('src', 'tools/capture_step40', 'tools/observations_step55', 'tools/observations_step56', 'tools/occlusion_step59'):
        sys.path.insert(0, str(root / directory))
    result = {name: importlib.import_module(name) for name in expected}
    for name, module in result.items():
        if Path(module.__file__).resolve() != root / expected[name]: raise AssertionError('Foreign module: ' + name)
    return result


def png(red, green, blue):
    def chunk(kind, value):
        return struct.pack('>I', len(value)) + kind + value + struct.pack('>I', zlib.crc32(kind + value) & 0xffffffff)
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', 2, 1, 8, 2, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(b'\0' + bytes((red, green, blue)) * 2)) + chunk(b'IEND', b''))


def camera(modules, camera_index, time_index=0):
    signature = {'resolution': [2, 1], 'matrix_world': [[1., 0., 0., float(camera_index) + time_index / 10],
        [0., 1., 0., 0.], [0., 0., 1., 3.], [0., 0., 0., 1.]], 'type': 'PERSP', 'ortho_scale': 6.,
        'lens': 20., 'sensor_fit': 'HORIZONTAL', 'sensor_width': 36., 'sensor_height': 18.,
        'shift': [0., 0.], 'clip': [0.05, 100.]}
    return modules['capture_core'].calibration(signature)


def make_fixture(root, modules):
    io = modules['dm55_io']
    recordings = {'recording_A': {'canonical_sha256': 'a' * 64, 'source_report_sha256': 'c' * 64},
                  'recording_B': {'canonical_sha256': 'b' * 64, 'source_report_sha256': 'c' * 64}}
    motion = {'model': 'constructed_fixture_only', 'recordings': recordings,
        'instances': [{'id': actor, 'recording_id': 'recording_A' if i % 2 == 0 else 'recording_B',
                       'source_person_id': 'source_person', 'translation_xy_m': [i, 0]} for i, actor in enumerate(ACTORS)],
        'clock_policy': 'exact_fixture_times', 'placement': 'constructed', 'interaction': 'no_simulation'}
    source = {'fps': 100, 'stage': {'room': {'fixture': True}, 'lighting': {'fixture': 'unchanged'}}, 'motion': motion, 'frames': []}
    truths = []
    for i, f in enumerate(FRAMES):
        t = (f - 1) / 100
        original = {'frame': f, 'time_seconds': t, 'people': [{'id': actor, 'root_position': [n, 0, 1],
                    'local_rotations': {joint: [1, 0, 0, 0] for joint in JOINTS}} for n, actor in enumerate(ACTORS)]}
        source['frames'].append(original)
        truths.append({'source_frame': f, 'source_sample_index': i, 'time_seconds': t, 'nominal_time_seconds': t,
            'people': [{'id': person['id'], 'canonical_state': copy.deepcopy(person),
                        'joints_world_m': {joint: [float(n), j / 100, 1.0 + i / 100] for j, joint in enumerate(JOINTS)}}
                       for n, person in enumerate(original['people'])]})
    provenance = {'schema': 'dancemotion.recording_instances_provenance.v1',
                  **{key: copy.deepcopy(motion[key]) for key in ('recordings', 'instances', 'clock_policy', 'placement', 'interaction')}}
    captures = []
    for label, names in [('fixed', CAMERAS[:4]), ('moving', CAMERAS[4:])]:
        ann = {'schema': modules['capture_core'].SCHEMA if label == 'fixed' else modules['capture_cameras'].CAPTURE_SCHEMA,
            'fixture_origin': 'constructed_not_native', 'source_manifest': PATHS['source'], 'source_fps': 100,
            'selected_source_frames': FRAMES[:], 'joint_names': JOINTS[:], 'camera_order': names[:],
            'recording_instances': copy.deepcopy(provenance), 'render_settings': {'fixture': True, 'resolution': [2, 1]},
            'frames': copy.deepcopy(truths), 'images': []}
        if label == 'fixed': ann['cameras'] = {name: camera(modules, c) for c, name in enumerate(names)}
        else: ann['camera_samples'] = {str(f): {names[0]: camera(modules, 4, i)} for i, f in enumerate(FRAMES)}
        for i, truth in enumerate(truths):
            for name in names:
                c = CAMERAS.index(name); raw = png(20 + i, 60 + c, 110)
                path = f'renders/capture_step65_{label}/{name}_{truth["source_frame"]:06d}.png'
                absolute = root / path; absolute.parent.mkdir(parents=True, exist_ok=True); absolute.write_bytes(raw)
                ann['images'].append({'source_frame': truth['source_frame'], 'time_seconds': truth['time_seconds'],
                    'camera_id': name, 'path': path, 'file': {'width': 2, 'height': 1, 'sha256': hashlib.sha256(raw).hexdigest()},
                    'people': [{'id': actor, 'joints': {joint: {'pixel_xy': [0.25 + j / 100, 0.5], 'depth_m': 2.0,
                                   'in_image': True, 'within_clip': True} for j, joint in enumerate(JOINTS)}} for actor in ACTORS]})
        captures.append({'annotation_path': f'data/capture_step65_{label}/annotations.json', 'annotations': ann})
    samples = {f'surface_{actor}_{i}': {'owner_id': actor, 'primitive': f'segment_{i}', 'object_name': actor + f'.segment_{i}.body',
                'object_part': 'body', 'local_triangle_index': i, 'vertex_indices': [0, 1, 2], 'barycentric': [1/3, 1/3, 1/3],
                'selection_axes': [[1, 0, 0]]} for actor in ACTORS for i in range(3)}
    plan = {'schema': 'dancemotion.material_surface_probe_plan.v1', 'samples': samples}
    design = {'source_frames': FRAMES[:], 'camera_order': CAMERAS[:], 'actor_ids': ACTORS[:],
              'fixed_camera_order': CAMERAS[:4], 'moving_camera': {'id': CAMERAS[-1]},
              'history_limit_samples_per_stream': 3,
              'availability_camera_selections': [CAMERAS[:], CAMERAS[:4], CAMERAS[4:], [], CAMERAS[:]],
              'expected_counts': {'people': 10, 'world_timestamps': 5, 'new_native_rgb_images': 25,
                                  'joint_targets_per_world_timestamp': 320, 'persistent_surface_samples': len(samples)}}
    identities = identity_rows(source, captures, modules)
    measurements = {'fixture_origin': 'constructed_not_native', 'samples': []}; evidence = {}
    states = list(modules['dm59_measure'].STATES)
    domains = {}
    for fi, frame in enumerate(identities['frames']):
        truth, f = frame['truth'], frame['truth']['source_frame']
        document = {'schema': 'dancemotion.oracle_view_evidence.v1', 'world_sample_id': frame['world_id'],
                    'source_frame': f, 'time_seconds': truth['time_seconds'], 'views': {}}
        domains[f] = {}
        for view in frame['views']:
            c = CAMERAS.index(view['camera_id']); projected = {p['id']: p['joints'] for p in view['image']['people']}
            records = {}
            for si, (sid, address) in enumerate(samples.items()):
                state = states[(fi + c + si) % len(states)]
                owner = ACTORS[(ACTORS.index(address['owner_id']) + 1) % 10] if state == 'occluded_other_dancer' else address['owner_id']
                hit = None if state in ('outside_camera_domain', 'boundary_unresolved') else {'owner_id': None if state == 'occluded_environment' else owner}
                records[sid] = {'state': state, 'hit': hit, 'domain_status': 'outside_image' if state == 'outside_camera_domain' else 'query'}
            document['views'][view['id']] = {'observation_id': view['observation_id'], 'camera_id': view['camera_id'],
                'joint_queries': [{'source_frame': f, 'source_sample_index': truth['source_sample_index'],
                    'time_seconds': truth['time_seconds'], 'camera_id': view['camera_id'], 'person_id': p['id'], 'joint': joint,
                    'recording_sample': p.get('recording_sample'),
                    'joint_world_m': p['joints_world_m'][joint], 'original_projection': projected[p['id']][joint], 'surface': {'fixture': True}}
                    for p in truth['people'] for joint in JOINTS], 'surface_samples': records}
            domains[f][view['camera_id']] = {'schema': 'dancemotion.actor_frustum_measurement.v1', 'relation': 'full',
                'body_geometry_in_view': True, 'actors': {actor: {'relation': 'full', 'intersecting_triangles': 2,
                    'vertices_inside_frustum': 3, 'vertices_outside_frustum': 0, 'minimum_normalized_image_margin': 0.1}
                    for actor in ACTORS}}
        relative = f'data/crowd_step65/evidence_{f:06d}.json'; evidence[f] = document
        measurements['samples'].append({'source_frame': f, 'evidence_file': relative, 'evidence_sha256': hashlib.sha256(io.encoded(document)).hexdigest()})
    objects = {PATHS['source']: source, PATHS['plan']: plan, PATHS['measurements']: measurements}
    objects.update({item['annotation_path']: item['annotations'] for item in captures})
    objects.update({row['evidence_file']: evidence[row['source_frame']] for row in measurements['samples']})
    for relative, value in objects.items():
        path = root / relative; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(io.encoded(value))
    return {'source': source, 'captures': captures, 'plan': plan, 'design': design, 'identities': identities,
            'measurements': measurements, 'evidence': evidence, 'domains': domains}


class CatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.modules = load_modules()

    def setUp(self):
        temp = tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup); self.root = Path(temp.name)
        self.fixture = make_fixture(self.root, self.modules)

    def build(self):
        f = self.fixture
        return build_catalog(self.root, f['source'], f['captures'], self.modules, f['measurements'], PATHS)

    def audit(self, values=None):
        return audit_catalog(*(values or self.build()), self.fixture['design'], self.modules)

    def save_evidence(self, frame):
        io = self.modules['dm55_io']; row = next(r for r in self.fixture['measurements']['samples'] if r['source_frame'] == frame)
        raw = io.encoded(self.fixture['evidence'][frame]); (self.root / row['evidence_file']).write_bytes(raw)
        row['evidence_sha256'] = hashlib.sha256(raw).hexdigest()
        (self.root / PATHS['measurements']).write_bytes(io.encoded(self.fixture['measurements']))

    def test_actual_sampled_calibration_and_original_references_are_used(self):
        rows = self.fixture['identities']['frames']
        moving = [next(v for v in row['views'] if v['camera_id'] == CAMERAS[-1]) for row in rows]
        self.assertEqual(len({_hash(v['camera']) for v in moving}), 5)
        for f, view in zip(FRAMES, moving): self.assertEqual(view['camera_pointer'], f'/camera_samples/{f}/{CAMERAS[-1]}')
        cat, store, sup = self.build()
        for frame in rows:
            for view in frame['views']:
                actual = cat.supervised(view['observation_id'])['view']
                self.assertEqual(store.resolve(actual['camera_sample_ref']), view['camera'])
                self.assertEqual(len(sup.target(view['observation_id'])['complete_pose']), 10)

    def test_capture_list_order_preserves_ids_and_references(self):
        reversed_rows = identity_rows(self.fixture['source'], list(reversed(self.fixture['captures'])), self.modules)
        self.assertEqual(reversed_rows, self.fixture['identities'])

    def test_missing_or_duplicate_observations_and_different_clocks_rejected(self):
        for change in ('missing', 'duplicate', 'time'):
            captures = copy.deepcopy(self.fixture['captures']); ann = captures[1]['annotations']
            if change == 'missing': ann['images'].pop()
            elif change == 'duplicate': ann['images'].append(copy.deepcopy(ann['images'][0]))
            else: ann['images'][0]['time_seconds'] += .01
            with self.subTest(change=change), self.assertRaises(ValueError): identity_rows(self.fixture['source'], captures, self.modules)

    def test_hidden_actor_or_joint_cannot_be_dropped(self):
        for change in ('actor', 'truth_joint', 'projected_joint'):
            captures = copy.deepcopy(self.fixture['captures']); ann = captures[1]['annotations']
            if change == 'actor': ann['frames'][0]['people'].pop()
            elif change == 'truth_joint': ann['frames'][0]['people'][0]['joints_world_m'].pop(JOINTS[-1])
            else: ann['images'][0]['people'][0]['joints'].pop(JOINTS[-1])
            with self.subTest(change=change), self.assertRaises(ValueError): identity_rows(self.fixture['source'], captures, self.modules)

    def test_camera_sample_cannot_masquerade_as_constant(self):
        captures = copy.deepcopy(self.fixture['captures']); ann = captures[1]['annotations']
        ann['cameras'] = ann['camera_samples'][str(FRAMES[0])]
        with self.assertRaises(ValueError): identity_rows(self.fixture['source'], captures, self.modules)

    def test_unknown_camera_time_and_divergent_complete_truth_rejected(self):
        for change in ('camera_time', 'world_truth', 'provenance'):
            captures = copy.deepcopy(self.fixture['captures']); ann = captures[1]['annotations']
            if change == 'camera_time': ann['camera_samples'].pop(str(FRAMES[0]))
            elif change == 'world_truth': ann['frames'][0]['people'][0]['joints_world_m'][JOINTS[0]][0] += 1
            else: ann['recording_instances']['recordings']['recording_A']['canonical_sha256'] = 'f' * 64
            with self.subTest(change=change), self.assertRaises(ValueError): identity_rows(self.fixture['source'], captures, self.modules)

    def test_passed_metadata_must_match_published_bytes(self):
        self.fixture['captures'][0]['annotations']['fixture_origin'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'saved bytes'): self.build()

    def test_wrong_world_camera_and_original_joint_evidence_rejected(self):
        for change in ('world', 'camera', 'joint', 'projection', 'time', 'recording', 'missing_sample', 'duplicate_joint', 'unknown_state'):
            original = copy.deepcopy(self.fixture['evidence'][701]); doc = self.fixture['evidence'][701]; row = next(iter(doc['views'].values()))
            if change == 'world': doc['world_sample_id'] = self.fixture['evidence'][725]['world_sample_id']
            elif change == 'camera': row['camera_id'] = 'room_unknown'
            elif change == 'joint': row['joint_queries'][0]['joint_world_m'] = [99., 99., 99.]
            elif change == 'projection': row['joint_queries'][0]['original_projection'] = {'pixel_xy': [99., 99.]}
            elif change == 'time': row['joint_queries'][0]['time_seconds'] += .01
            elif change == 'recording': row['joint_queries'][0]['recording_sample'] = {'source': 'substituted'}
            elif change == 'missing_sample': row['surface_samples'].pop(next(iter(row['surface_samples'])))
            elif change == 'duplicate_joint': row['joint_queries'][1] = copy.deepcopy(row['joint_queries'][0])
            else: row['surface_samples'][next(iter(row['surface_samples']))]['state'] = 'looks_visible'
            self.save_evidence(701)
            with self.subTest(change=change), self.assertRaises(ValueError): self.build()
            self.fixture['evidence'][701] = original; self.save_evidence(701)

    def test_bound_image_and_evidence_bytes_cannot_change(self):
        path = self.root / self.fixture['captures'][0]['annotations']['images'][0]['path']; old = path.read_bytes(); path.write_bytes(old + b'changed')
        with self.assertRaisesRegex(ValueError, 'artifact bytes changed'): self.build()
        path.write_bytes(old)
        path = self.root / self.fixture['measurements']['samples'][0]['evidence_file']; path.write_bytes(path.read_bytes() + b' ')
        with self.assertRaisesRegex(ValueError, 'artifact bytes changed'): self.build()

    def test_all_current_subsets_preserve_ten_complete_targets(self):
        report = self.audit()
        self.assertEqual(report['subset_count'], 160); self.assertEqual(report['observation_count'], 25)
        self.assertEqual(report['temporal_reader_ticks'], 20)
        for frame in report['frames']:
            self.assertEqual(frame['joint_target_count'], 320); self.assertEqual(frame['complete_actor_ids'], ACTORS)
            empty = next(s for s in frame['subsets'] if not s['selected_camera_ids'])
            self.assertTrue(all(p['exposed_sample_count'] == 0 and p['unsupported_sample_count'] == 3 for p in empty['per_actor']))
            for subset in frame['subsets']:
                self.assertEqual(subset['complete_pose_sha256'], frame['complete_pose_sha256'])
                self.assertTrue(all(set(p['contributing_observation_ids']) <= set(subset['observation_ids']) for p in subset['per_actor']))

    def test_withheld_history_ages_without_becoming_current_coverage(self):
        report = self.audit(); scenario = next(s for s in report['temporal_scenarios'] if s['id'] == 'delivery_5_4_1_0_5')
        packets = scenario['packets']; self.assertEqual([len(p['new_observation_ids']) for p in packets], [5, 4, 1, 0, 5])
        self.assertTrue(all(p['exposed_sample_count'] == 0 for p in packets[3]['current_per_actor']))
        self.assertEqual(len(packets[3]['histories']), 5)
        self.assertTrue(all(h['newest_age_s'] > 0 for h in packets[3]['histories']))
        self.assertTrue(all(h['newest_age_s'] == 0 and len(h['observation_ids']) == 3 for h in packets[4]['histories']))
        cat, _, _ = self.build(); by_camera = {cat.supervised(oid)['view']['source_camera_id']: row['stream_id'] for oid, row in cat.by_id.items()}
        last = {h['stream_token']: h for h in packets[-1]['histories']}
        for camera_id in CAMERAS[:4]:
            got = [cat.supervised(oid)['world_sample']['source_frame'] for oid in last[by_camera[camera_id]]['observation_ids']]
            self.assertEqual(got, [701, 725, 797])
        got = [cat.supervised(oid)['world_sample']['source_frame'] for oid in last[by_camera[CAMERAS[-1]]]['observation_ids']]
        self.assertEqual(got, [701, 749, 797])

    def test_wrong_camera_reference_rejected_even_if_structurally_resolvable(self):
        cat, store, sup = self.build()
        oid = next(oid for oid in cat.by_id if cat.supervised(oid)['view']['source_camera_id'] == CAMERAS[-1])
        v = cat.supervision['views'][cat.supervision['bindings'][oid]['view_id']]
        current = cat.supervised(oid)['world_sample']['source_frame']; other = 725 if current != 725 else 701
        v['camera_sample_ref']['pointer'] = f'/camera_samples/{other}/{CAMERAS[-1]}'
        with self.assertRaisesRegex(ValueError, 'per-time camera reference'): self.audit((cat, store, sup))

    def test_inherited_readers_reject_cross_time_duplicate_and_future_inputs(self):
        cat, store, sup = self.build(); by_frame = {f: [oid for oid in cat.by_id if cat.supervised(oid)['world_sample']['source_frame'] == f] for f in FRAMES}
        first, later = by_frame[701][0], by_frame[725][1]
        for ids in ([first, first], [first, later]):
            with self.subTest(ids=ids), self.assertRaises(ValueError): sup.coverage(ids)
        reader = self.modules['dm56_temporal'].TemporalReader(cat, store, max_history=3)
        reader.advance(7.0, by_frame[701])
        with self.assertRaises(ValueError): reader.advance(7.24, by_frame[749])
        packet = reader.advance(7.24, by_frame[725])
        self.assertTrue(all(len(h.observations) == 2 for h in packet.histories))
        self.assertTrue(all({f.name for f in fields(value)} == {'observation_token', 'stream_token', 'timestamp_s', 'width', 'height', 'png_bytes'}
                            for value in packet.new_observations))


def _hash(value): return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


if __name__ == '__main__': unittest.main(verbosity=2)
