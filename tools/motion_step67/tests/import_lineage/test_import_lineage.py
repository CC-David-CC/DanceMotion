#!/usr/bin/env python3
"""Actual recording import plus constructed metadata boundary tests for Step67.

The complete returned Step66 canonical bytes exercise the unchanged decoder.
Old accepted instances/receipts and the actual Step65 capture metadata exercise
serialization equivalence. Constructed camera/catalog metadata tests lineage
joins only: no RGB image, native Blender run, surface visibility, physical score,
training approval or generalization evidence is manufactured here.
"""
from __future__ import annotations

import argparse
import ast
from contextlib import contextmanager
import copy
import gzip
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
WORK = HERE.parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--project', type=Path, default=WORK / 'step65_test_project')
parser.add_argument('--step66-root', type=Path, default=WORK / 'step66_return')
parser.add_argument('--step65-root', type=Path, default=WORK / 'step65_return')
parser.add_argument('--results', type=Path, default=HERE / 'import_lineage_tests.json')
ARGS = parser.parse_args()
PROJECT, STEP66, STEP65 = ARGS.project.resolve(), ARGS.step66_root.resolve(), ARGS.step65_root.resolve()
REPORT = 'data/mujoco_step66/report.json'
PARENT = 'data/mujoco_step50/report.json'
STAGE = 'data/phrase_step33.json'
BODY = ('src/kinematics.py', 'src/body_geometry.py', 'src/surface_geometry.py', 'src/shoe_geometry.py')
for directory in ('src', 'tools/capture_step40', 'tools/observations_step55'):
    sys.path.insert(0, str(PROJECT / directory))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encoded(value):
    return (json.dumps(value, indent=2, allow_nan=False) + '\n').encode()


def read(path):
    return json.loads(Path(path).read_bytes())


RM_OLD = load('accepted_recorded_motion_before_step67', HERE / 'fixtures/recorded_motion_before.py')
RM = load('recorded_motion', HERE / 'recorded_motion.py')
ADAPTER_OLD = load('accepted_dm65_catalog_before_step67', HERE / 'fixtures/dm65_catalog_before.py')
ADAPTER = load('candidate_dm65_catalog_step67', HERE / 'dm65_catalog.py')
MODULES = {name: importlib.import_module(name)
           for name in ('dm55_io', 'dm55_adapter', 'dm55_catalog', 'capture_core', 'capture_cameras')}
R66_RAW = (STEP66 / REPORT).read_bytes()
R66 = json.loads(R66_RAW)
PARENT_RAW = (PROJECT / PARENT).read_bytes()
PARENT_REPORT = json.loads(PARENT_RAW)
SNAPSHOT = {path: (PROJECT / path).read_bytes()
            for path in (*BODY, STAGE, PARENT, 'data/mujoco_step50/actuated_model.xml')}
for name in ('report.json', 'actuated_model.xml', *(trial['canonical_file'] for trial in R66['trials'])):
    relative = 'data/mujoco_step66/' + name
    SNAPSHOT[relative] = (STEP66 / relative).read_bytes()
SOURCE_HASHES = {relative: sha(raw) for relative, raw in SNAPSHOT.items()}


@contextmanager
def source_root():
    with tempfile.TemporaryDirectory(prefix='step67-source-contract-') as directory:
        root = Path(directory)
        for relative, raw in SNAPSHOT.items():
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        yield root


def request(label, *, actor='dancer_001'):
    return {'schema': RM.INSTANCE_REQUEST_SCHEMA, 'stage_source': STAGE,
            'instances': [{'id': actor, 'report': REPORT, 'trial': label,
                           'translation_xy_m': [0, 0]}]}


def mutate_report(root, operation):
    value = read(root / REPORT)
    operation(value)
    (root / REPORT).write_bytes(encoded(value))
    return value


def mutate_parent(root, operation):
    parent = read(root / PARENT)
    operation(parent)
    raw = encoded(parent)
    (root / PARENT).write_bytes(raw)
    def update(report):
        report['parent_report_sha256'] = report['plan']['parent_report_sha256'] = sha(raw)
        report['input_sha256'][PARENT] = sha(raw)
    mutate_report(root, update)


def descriptor(clip):
    return next(iter(clip['motion']['recordings'].values()))


def metadata_catalog(episodes):
    """Minimal real Catalog metadata; no image materialization or measurement."""
    catalog_module = MODULES['dm55_catalog']
    observations, assets = [], {}
    truth = {'schema': 'dancemotion.observation_supervision.v1', 'episodes': {},
             'world_samples': {}, 'views': {}, 'sessions': {}, 'bindings': {}}
    for index, tokens in enumerate(episodes):
        oid, sid, eid, wid, vid, session = [prefix + str(index) for prefix in
                                           ('obs_', 'stream_', 'episode_', 'world_', 'view_', 'session_')]
        aid = 'constructed_asset_' + str(index)
        assets[aid] = {'kind': 'rgb_image', 'path': 'renders/constructed_test_only.png', 'sha256': '0' * 64}
        observations.append({'id': oid, 'stream_id': sid, 'timestamp_s': 0.,
                             'width': 1, 'height': 1, 'image_asset_id': aid})
        truth['episodes'][eid] = {'lineage_tokens': tokens, 'split_assignment': 'unassigned'}
        truth['world_samples'][wid] = {'episode_id': eid, 'timestamp_s': 0.}
        truth['views'][vid] = {'world_sample_id': wid, 'source_camera_id': 'constructed_camera',
                               'surface_query_indices': []}
        truth['sessions'][session] = {'episode_id': eid}
        truth['bindings'][oid] = {'view_id': vid, 'appearance_session_id': session}
    return catalog_module.Catalog({'schema': 'dancemotion.sensor_observations.v1',
                                  'input_profile': catalog_module.PROFILE, 'items': observations}, truth, assets)


def constructed_capture_headers(clip, receipt):
    """Actual pure export-header/lineage code, with explicit non-native views."""
    core = MODULES['capture_core']
    inspected = read(PROJECT / 'data/physics_step63_left_inspection_report.json')
    selected = [clip['frames'][0], clip['frames'][250]]
    bundle = {'clip': clip, 'source_relative': 'data/constructed_capture_header_test.json',
              'report_relative': 'data/constructed_native_report_NOT_EXECUTED.json',
              'blend_relative': 'scenes/constructed_NOT_CREATED.blend',
              'selected': selected, 'capture_schedule': {'fixture_scope': 'constructed metadata only'},
              'schedule_file': None, 'report': {'fixed_cameras': inspected['fixed_cameras']},
              'input_sha256': receipt['input_sha256']}
    fixed = core.dataset_header(bundle, 'constructed_fixed')
    moving = core.dataset_header({**bundle, 'camera_request': {'camera_order': ['constructed_moving']},
                                 'camera_request_file': 'data/constructed_camera_NOT_EXECUTED.json'},
                                'constructed_moving')
    stand_in = fixed['cameras'][core.CAMERAS[0]]
    moving['camera_samples'] = {str(frame['source_frame']): {'constructed_moving': copy.deepcopy(stand_in)}
                                for frame in moving['frames']}
    for annotations in (fixed, moving):
        annotations['fixture_scope'] = 'Constructed metadata with actual canonical states; no native camera sampling or RGB exists.'
        for frame in annotations['frames']:
            for camera in annotations['camera_order']:
                calibration = MODULES['capture_cameras'].camera_at(annotations, frame['source_frame'], camera)
                annotations['images'].append({
                    'source_frame': frame['source_frame'], 'time_seconds': frame['time_seconds'],
                    'camera_id': camera, 'people': core.expected_image_people(frame, calibration),
                    'path': 'renders/constructed_NOT_RENDERED_' + camera + '_' + str(frame['source_frame']) + '.png',
                    'file': {'sha256': sha(encoded([camera, frame['source_frame']])),
                             'width': 1280, 'height': 720}})
    return [{'annotation_path': 'data/constructed_' + name + '/annotations.json', 'annotations': annotations}
            for name, annotations in (('fixed', fixed), ('moving', moving))]


class ImportLineageTests(unittest.TestCase):
    def test_canonical_decoder_and_pose_compilers_are_ast_unchanged(self):
        before = ast.parse((HERE / 'fixtures/recorded_motion_before.py').read_text())
        after = ast.parse((HERE / 'recorded_motion.py').read_text())
        for name in ('read_recording', 'compile_import', 'compile_instances', 'place_person',
                     'validate_instance_request', 'request_from_motion', 'annotation_provenance',
                     'validate_recorded_clip', 'recheck_inputs'):
            with self.subTest(function=name):
                a = next(node for node in before.body if isinstance(node, ast.FunctionDef) and node.name == name)
                b = next(node for node in after.body if isinstance(node, ast.FunctionDef) and node.name == name)
                self.assertEqual(ast.dump(a), ast.dump(b))

    def test_historical_singleton_receipts_and_serialization_are_exact(self):
        for label in ('whole_left_1000hz', 'whole_right_1000hz'):
            with self.subTest(label=label):
                old_clip, old_receipt = RM_OLD.compile_import(PROJECT, PARENT, label, STAGE)
                new_clip, new_receipt = RM.compile_import(PROJECT, PARENT, label, STAGE)
                self.assertEqual(encoded(new_clip), encoded(old_clip))
                self.assertEqual(encoded(new_receipt), encoded(old_receipt))
                self.assertNotIn('source_lineage', new_clip['motion'])

    def test_historical_52_63_64_instances_remain_exact(self):
        cases = [('data/step52/instances.json', 'data/physics_step52.json'),
                 ('data/step52_ten/instances.json', 'data/physics_step52_ten.json'),
                 ('data/pose_step63/left_instances.json', 'data/physics_step63_left.json'),
                 ('data/pose_step63/right_instances.json', 'data/physics_step63_right.json'),
                 ('data/attribution_step64/instances.json', 'data/physics_step64.json')]
        for request_path, scene_path in cases:
            with self.subTest(scene=scene_path):
                value = read(PROJECT / request_path)
                before, old_receipt = RM_OLD.compile_instances(PROJECT, value)
                after, new_receipt = RM.compile_instances(PROJECT, value)
                self.assertEqual(after, read(PROJECT / scene_path))
                self.assertEqual(encoded(after), encoded(before))
                self.assertEqual(encoded(new_receipt), encoded(old_receipt))
                self.assertEqual(RM.validate_recorded_clip(after, PROJECT), old_receipt)

    def test_all_six_actual_step66_recordings_use_common_decoder_exactly(self):
        with source_root() as root:
            for trial in R66['trials']:
                with self.subTest(label=trial['label']):
                    clip, receipt = RM.compile_instances(root, request(trial['label']))
                    rows, _ = RM_OLD.read_recording(SNAPSHOT['data/mujoco_step66/' + trial['canonical_file']], trial)
                    self.assertEqual(len(clip['frames']), len(rows))
                    for index, (frame, row) in enumerate(zip(clip['frames'], rows)):
                        expected_person = copy.deepcopy(row['person']); expected_person['id'] = 'dancer_001'
                        self.assertEqual(frame, {'frame': index + 1, 'time_seconds': row['time_seconds'], 'people': [expected_person]})
                    recording = descriptor(clip)
                    self.assertEqual(recording['source_report_sha256'], sha(R66_RAW))
                    self.assertEqual(recording['canonical_sha256'], trial['canonical_sha256'])
                    self.assertEqual(recording['source_lineage'], {
                        'schema': RM.SOURCE_LINEAGE_SCHEMA,
                        'ancestor_reports': [{'source_report': PARENT, 'source_report_sha256': sha(PARENT_RAW)}],
                        'split_assignment': 'unassigned'})
                    source_receipt = next(iter(receipt['source_recordings'].values()))
                    self.assertEqual(source_receipt['source_motion_verdict'], trial['motion_verdict'])
                    self.assertEqual(source_receipt['source_lineage'], recording['source_lineage'])
                    self.assertEqual(receipt['input_sha256'][PARENT], sha(PARENT_RAW))
                    self.assertEqual(receipt['input_sha256']['data/mujoco_step50/actuated_model.xml'], R66['model_sha256'])
                    self.assertIs(receipt['stored_timestamps_preserved'], True)
                    self.assertEqual(receipt['simulation_steps_performed'], 0)
                    self.assertEqual(RM.validate_recorded_clip(clip, root), receipt)
                    RM.recheck_inputs(root, receipt)

    def test_step66_status_is_supported_without_relabeling_its_report(self):
        with source_root() as root:
            old = (root / REPORT).read_bytes()
            with self.assertRaisesRegex(ValueError, 'completed supported'):
                RM_OLD.compile_instances(root, request('synchronous_arms_1000hz'))
            RM.compile_instances(root, request('synchronous_arms_1000hz'))
            self.assertEqual((root / REPORT).read_bytes(), old)

    def test_schema_status_pairs_are_not_interchangeable(self):
        for schema, status in ((RM.PILOT_REPORT_SCHEMA, 'MOVING_TARGET_EXPERIMENT_COMPLETE'),
                               (RM.WHOLE_BODY_REPORT_SCHEMA, 'MOTION_QUALIFICATION_PILOT_EXECUTION_COMPLETE'),
                               ('unknown.report.v1', R66['status'])):
            with self.subTest(schema=schema, status=status), source_root() as root:
                mutate_report(root, lambda report: report.update(schema=schema, status=status))
                with self.assertRaisesRegex(ValueError, 'completed supported'):
                    RM.compile_instances(root, request('synchronous_arms_1000hz'))

    def test_complete_failed_motion_remains_importable_without_promotion(self):
        with source_root() as root:
            def fail(report):
                trial = next(t for t in report['trials'] if t['label'] == 'synchronous_arms_1000hz')
                verdict = trial['motion_verdict']
                check = next(iter(verdict['checks']))
                verdict['checks'][check] = False
                verdict['passed'] = False
                verdict['failed_checks'] = [name for name, value in verdict['checks'].items() if not value]
                verdict['status'] = 'JOINT_MOTION_NOT_ESTABLISHED'
            changed = mutate_report(root, fail)
            _, receipt = RM.compile_instances(root, request('synchronous_arms_1000hz'))
            original_verdict = next(t for t in changed['trials'] if t['label'] == 'synchronous_arms_1000hz')['motion_verdict']
            source_receipt = next(iter(receipt['source_recordings'].values()))
            self.assertEqual(source_receipt['source_motion_verdict'], original_verdict)
            self.assertIs(source_receipt['source_motion_verdict']['passed'], False)
            self.assertEqual(source_receipt['status'], 'RECORDED_MOTION_SOURCE_VERIFIED')

    def test_partial_trial_is_rejected_even_with_all_canonical_bytes_present(self):
        with source_root() as root:
            def partial(report):
                next(t for t in report['trials'] if t['label'] == 'synchronous_arms_1000hz')['completed'] = False
            mutate_report(root, partial)
            with self.assertRaisesRegex(ValueError, 'requires a complete trial'):
                RM.compile_instances(root, request('synchronous_arms_1000hz'))

    def test_parent_plan_hash_binding_and_ordinary_file_are_required(self):
        for change in ('missing_declaration', 'plan_mismatch', 'unbound_hash', 'bad_bound_bytes', 'missing_file', 'ambiguous_paths', 'cyclic_path'):
            with self.subTest(change=change), source_root() as root:
                def mutation(report):
                    if change == 'missing_declaration': report.pop('parent_report_sha256')
                    elif change == 'plan_mismatch': report['plan']['parent_report_sha256'] = '0' * 64
                    elif change in ('unbound_hash', 'bad_bound_bytes'):
                        report['parent_report_sha256'] = report['plan']['parent_report_sha256'] = '0' * 64
                        if change == 'bad_bound_bytes': report['input_sha256'][PARENT] = '0' * 64
                    elif change == 'ambiguous_paths':
                        report['input_sha256']['data/parent_alias.json'] = report['parent_report_sha256']
                    elif change == 'cyclic_path':
                        report['input_sha256'].pop(PARENT)
                        report['input_sha256'][REPORT] = report['parent_report_sha256']
                mutate_report(root, mutation)
                if change == 'missing_file': (root / PARENT).unlink()
                if change == 'ambiguous_paths': (root / 'data/parent_alias.json').write_bytes(PARENT_RAW)
                with self.assertRaises(ValueError): RM.compile_instances(root, request('synchronous_arms_1000hz'))

    def test_parent_schema_status_model_body_and_stage_must_match_declared_contract(self):
        changes = {
            'unknown_schema': lambda p: p.update(schema='unknown.parent.v1'),
            'wrong_supported_schema': lambda p: p.update(schema=RM.REPORT_SCHEMA),
            'wrong_status': lambda p: p.update(status='NOT_COMPLETE'),
            'changed_model': lambda p: p.update(model_sha256='0' * 64),
            'changed_body': lambda p: p['input_sha256'].update({'src/kinematics.py': '0' * 64}),
            'changed_stage': lambda p: p['input_sha256'].update({STAGE: '0' * 64}),
            'undeclared_legacy_parent': lambda p: p.update(parent_report_sha256=sha(R66_RAW)),
        }
        for name, operation in changes.items():
            with self.subTest(change=name), source_root() as root:
                mutate_parent(root, operation)
                with self.assertRaises(ValueError): RM.compile_instances(root, request('synchronous_arms_1000hz'))

    def test_duplicate_json_parent_and_changed_parent_model_bytes_are_rejected(self):
        for change in ('duplicate_json', 'changed_model_bytes'):
            with self.subTest(change=change), source_root() as root:
                if change == 'duplicate_json':
                    bad = b'{"schema":"first","schema":"second"}'
                    (root / PARENT).write_bytes(bad)
                    def update(report):
                        report['parent_report_sha256'] = report['plan']['parent_report_sha256'] = sha(bad)
                        report['input_sha256'][PARENT] = sha(bad)
                    mutate_report(root, update)
                else:
                    (root / 'data/mujoco_step50/actuated_model.xml').write_bytes(b'changed')
                with self.assertRaises(ValueError): RM.compile_instances(root, request('synchronous_arms_1000hz'))

    def test_parented_split_state_is_preserved_and_cannot_be_silently_reassigned(self):
        for where in ('report', 'plan', 'both'):
            with self.subTest(where=where), source_root() as root:
                def change(report):
                    if where in ('report', 'both'): report['split_assignment'] = 'train'
                    if where in ('plan', 'both'): report['plan']['split_assignment'] = 'train'
                mutate_report(root, change)
                with self.assertRaisesRegex(ValueError, 'unassigned split'):
                    RM.compile_instances(root, request('synchronous_arms_1000hz'))

    def test_lineage_descriptor_rejects_cycles_duplicates_and_invalid_references(self):
        with source_root() as root:
            clip, _ = RM.compile_instances(root, request('synchronous_arms_1000hz'))
            good = descriptor(clip)
            for change in ('self_hash', 'self_path', 'duplicate', 'bad_hash', 'escaping_path', 'unknown_schema', 'empty'):
                with self.subTest(change=change):
                    record = copy.deepcopy(good); lineage = record['source_lineage']; ancestors = lineage['ancestor_reports']
                    if change == 'self_hash': ancestors[0]['source_report_sha256'] = record['source_report_sha256']
                    elif change == 'self_path': ancestors[0]['source_report'] = record['source_report']
                    elif change == 'duplicate': ancestors.append(copy.deepcopy(ancestors[0]))
                    elif change == 'bad_hash': ancestors[0]['source_report_sha256'] = 'not-a-hash'
                    elif change == 'escaping_path': ancestors[0]['source_report'] = '../outside.json'
                    elif change == 'unknown_schema': lineage['schema'] = 'unknown.lineage.v1'
                    else: lineage['ancestor_reports'] = []
                    with self.assertRaises(ValueError): RM.source_lineage_tokens({'recording': record})

    def test_scene_cannot_strip_or_replace_ancestor_provenance(self):
        with source_root() as root:
            clip, _ = RM.compile_instances(root, request('synchronous_arms_1000hz'))
            for mutation in ('strip', 'replace'):
                with self.subTest(mutation=mutation):
                    altered = copy.deepcopy(clip); record = descriptor(altered)
                    if mutation == 'strip': record.pop('source_lineage')
                    else: record['source_lineage']['ancestor_reports'][0]['source_report_sha256'] = '0' * 64
                    with self.assertRaisesRegex(ValueError, 'Scene differs'):
                        RM.validate_recorded_clip(altered, root)

    def test_no_cross_rate_clock_repair_is_introduced(self):
        with source_root() as root:
            req = request('synchronous_arms_1000hz')
            req['instances'].append({'id': 'dancer_002', 'report': REPORT,
                                     'trial': 'synchronous_arms_2000hz', 'translation_xy_m': [0, 0]})
            with self.assertRaisesRegex(ValueError, 'exact stored sample clock'):
                RM.compile_instances(root, req)

    def test_actual_step65_generic_identity_rows_and_tokens_are_unchanged(self):
        source = read(PROJECT / 'data/physics_step52_ten.json')
        captures = [{'annotation_path': 'data/capture_step65_' + name + '/annotations.json',
                     'annotations': read(STEP65 / ('data/capture_step65_' + name + '/annotations.json'))}
                    for name in ('fixed', 'moving')]
        before = ADAPTER_OLD.identity_rows(source, captures, MODULES)
        after = ADAPTER.identity_rows(source, captures, MODULES)
        self.assertEqual(encoded(before), encoded(after))
        expected = sorted({token for recording in source['motion']['recordings'].values()
                           for token in ('recording:' + recording['canonical_sha256'],
                                         'experiment:' + recording['source_report_sha256'])})
        self.assertEqual(after['lineage_tokens'], expected)

    def test_existing_fixed_moving_header_and_generic_adapter_retain_ancestry(self):
        with source_root() as root:
            clip, receipt = RM.compile_instances(root, request('cross_phase_arms_1000hz'))
            captures = constructed_capture_headers(clip, receipt)
            for capture in captures:
                annotations = capture['annotations']
                self.assertEqual(annotations['recording_instances'], RM.annotation_provenance(clip))
                self.assertEqual(annotations['input_sha256'][PARENT], sha(PARENT_RAW))
                self.assertEqual(annotations['frames'][1]['source_frame'], 251)
                self.assertEqual(annotations['frames'][1]['time_seconds'], clip['frames'][250]['time_seconds'])
            rows = ADAPTER.identity_rows(clip, captures, MODULES)
            expected = RM.source_lineage_tokens(clip['motion']['recordings'])
            self.assertEqual(rows['lineage_tokens'], expected)
            self.assertIn('experiment:' + sha(PARENT_RAW), expected)
            self.assertIn('experiment:' + sha(R66_RAW), expected)
            self.assertEqual(len(rows['frames']), 2)
            self.assertTrue(all(len(frame['views']) == 5 for frame in rows['frames']))

    def test_actual_parent_overlap_rejects_cross_split_without_new_catalog_path(self):
        with source_root() as root:
            old_clip, _ = RM.compile_import(PROJECT, PARENT, 'whole_right_1000hz', STAGE)
            old_tokens = RM.source_lineage_tokens({'old': old_clip['motion']})
            new_tokens = []
            for label in ('synchronous_arms_1000hz', 'cross_phase_arms_1000hz'):
                clip, _ = RM.compile_instances(root, request(label))
                tokens = RM.source_lineage_tokens(clip['motion']['recordings'])
                self.assertEqual(set(old_tokens) & set(tokens), {'experiment:' + sha(PARENT_RAW)})
                new_tokens.append(tokens)
            catalog = metadata_catalog([old_tokens, *new_tokens])
            MODULES['dm55_catalog'].validate_splits(catalog, {oid: 'unassigned' for oid in catalog.by_id})
            with self.assertRaisesRegex(ValueError, 'Related source lineage'):
                MODULES['dm55_catalog'].validate_splits(catalog, {'obs_0': 'train', 'obs_1': 'test', 'obs_2': 'test'})
            self.assertTrue(all(episode['split_assignment'] == 'unassigned'
                                for episode in catalog.supervision['episodes'].values()))


if __name__ == '__main__':
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ImportLineageTests))
    unchanged = all(((STEP66 if path.startswith('data/mujoco_step66/') else PROJECT) / path).read_bytes() == raw
                    for path, raw in SNAPSHOT.items())
    artifact = {
        'status': 'STEP67_RECORDED_SOURCE_LINEAGE_TESTS_PASSED' if result.wasSuccessful() and unchanged else 'FAILED',
        'tests_run': result.testsRun, 'failures': len(result.failures), 'errors': len(result.errors),
        'actual_step66_trials_decoded': len(R66['trials']),
        'actual_step66_canonical_samples': sum(trial['canonical_samples'] for trial in R66['trials']),
        'source_report_sha256': sha(R66_RAW), 'parent_report_sha256': sha(PARENT_RAW),
        'actual_source_files_unchanged': unchanged,
        'source_sha256': SOURCE_HASHES,
        'payload_sha256': {name: sha((HERE / name).read_bytes()) for name in ('recorded_motion.py', 'dm65_catalog.py')},
        'historical_fixture_sha256': {name: sha((HERE / 'fixtures' / name).read_bytes())
                                     for name in ('recorded_motion_before.py', 'dm65_catalog_before.py')},
        'test_source_sha256': sha(Path(__file__).read_bytes()),
        'scope': 'Actual canonical recording import and historical value/serialization equivalence; constructed metadata tests for ancestry joins and the unchanged Catalog split rule. No native render, simulation, physical regrading, sensor visibility, training approval or split assignment.',
    }
    ARGS.results.write_bytes(encoded(artifact))
    print(json.dumps(artifact, indent=2))
    raise SystemExit(0 if result.wasSuccessful() and unchanged else 1)
