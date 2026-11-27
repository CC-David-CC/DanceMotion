#!/usr/bin/env python3
"""Reader/reference tests with constructed exposure records, never native evidence.

The actual Step67 source scenes, annotations and PNG bytes are copied into an
isolated temporary fixture. Surface states and joint-query rows are constructed
only to exercise the unchanged Catalog/Store/Supervisor boundary. These tests do
not execute Blender, copy evaluated meshes, establish visibility, or qualify a
new physical or learned result.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import importlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time

sys.dont_write_bytecode = True


def bind(project, package):
    for folder in ('src', 'tools/capture_step40', 'tools/observations_step55',
                   'tools/occlusion_step59', 'tools/crowd_step65'):
        sys.path.insert(0, str(project / folder))
    sys.path.insert(0, str(package))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    names = ('capture_core', 'capture_cameras', 'dm55_io', 'dm55_adapter',
             'dm55_catalog', 'dm59_measure', 'dm59_supervision', 'dm65_catalog')
    modules = {name: importlib.import_module(name) for name in names}
    for name, module in modules.items():
        assert Path(module.__file__).resolve().is_relative_to(project), name
    audit = importlib.import_module('dm68_catalog')
    return modules, audit


def create_fixture(project, root, modules, name):
    io = modules['dm55_io']
    old_plan = io.strict((project / 'data/motion_step67/plan.json').read_bytes())
    original = next(case for case in old_plan['cases'] if case['name'] == name)
    source_path = original['paths']['source']
    source = io.strict((project / source_path).read_bytes())
    captures = []
    files = [source_path]
    for part in ('fixed', 'moving'):
        relative = 'data/' + original['paths'][part + '_capture'] + '/annotations.json'
        ann = io.strict((project / relative).read_bytes())
        captures.append({'annotation_path': relative, 'annotations': ann})
        files.append(relative)
        files.extend(image['path'] for image in ann['images'])
    for relative in files:
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(project / relative, target)
    case = {'name': name, 'source': source_path, 'work': 'data/constructed_reader_test/' + name,
            'source_frames': original['selected_source_frames'], 'actor_ids': ['dancer_001'],
            'camera_order': [*modules['capture_core'].CAMERAS, 'camera_sweep_001'],
            'lineage_tokens': original['lineage_tokens']}
    path = root / case['work']
    path.mkdir(parents=True)
    plan = {
        'schema': 'dancemotion.material_surface_probe_plan.v1',
        'fixture_scope': 'CONSTRUCTED_READER_TEST_ONLY_NO_NATIVE_SURFACE_EVIDENCE',
        'samples': {f'constructed_surface_{index:03d}': {
            'owner_id': 'dancer_001', 'primitive': 'constructed_part'} for index in range(414)},
    }
    (path / 'surface_plan.json').write_bytes(io.encoded(plan))
    identities = modules['dm65_catalog'].identity_rows(source, captures, modules)
    summary = {'schema': 'dancemotion.step68.native_measurement.v1',
               'status': 'NEW_MOTION_NATIVE_EVIDENCE_WRITTEN', 'case': name,
               'fixture_scope': 'CONSTRUCTED_SCHEMA_TEST_ONLY_NOT_NATIVE_COMPLETION',
               'samples': []}
    for frame_number, frame in enumerate(identities['frames']):
        t = frame['truth']
        f = t['source_frame']
        views = {}
        for camera_number, view in enumerate(frame['views']):
            projected = {person['id']: person['joints'] for person in view['image']['people']}
            queries = []
            for person in t['people']:
                for joint, point in person['joints_world_m'].items():
                    queries.append({'source_frame': f, 'source_sample_index': t['source_sample_index'],
                        'time_seconds': t['time_seconds'], 'camera_id': view['camera_id'],
                        'person_id': person['id'], 'joint': joint,
                        'recording_sample': copy.deepcopy(person['recording_sample']),
                        'joint_world_m': point, 'original_projection': projected[person['id']][joint],
                        'fixture_scope': 'CONSTRUCTED_QUERY_ROW_NOT_RAYCAST'})
            records = {sid: {'state': modules['dm59_measure'].STATES[
                (sample_number + camera_number + frame_number) % len(modules['dm59_measure'].STATES)]}
                for sample_number, sid in enumerate(plan['samples'])}
            views[view['id']] = {'observation_id': view['observation_id'], 'camera_id': view['camera_id'],
                                'joint_queries': queries, 'surface_samples': records}
        evidence = {'schema': 'dancemotion.oracle_view_evidence.v1',
                    'world_sample_id': frame['world_id'], 'source_frame': f,
                    'time_seconds': t['time_seconds'], 'views': views,
                    'fixture_scope': 'CONSTRUCTED_READER_TEST_ONLY_NO_NATIVE_SURFACE_EVIDENCE'}
        relative = case['work'] + f'/evidence_{f:06d}.json'
        (root / relative).write_bytes(io.encoded(evidence))
        summary['samples'].append({'source_frame': f, 'evidence_file': relative,
                                   'evidence_sha256': io.file_hash(root / relative)})
    (path / 'measurements.json').write_bytes(io.encoded(summary))
    return {'case': case, 'source': source, 'captures': captures, 'summary': summary, 'plan': plan}


@contextlib.contextmanager
def changed(path, raw):
    original = path.read_bytes()
    try:
        path.write_bytes(raw)
        yield
    finally:
        path.write_bytes(original)


def merge_test_catalogs(catalogs, modules):
    """Existing multi-episode schema, constructed only for rejection tests."""
    observations = copy.deepcopy(catalogs[0].observations)
    observations['items'] = []
    truth = {'schema': 'dancemotion.observation_supervision.v1'}
    assets = {}
    for field in ('episodes', 'sessions', 'world_samples', 'views', 'bindings'):
        truth[field] = {}
    for catalog in catalogs:
        observations['items'].extend(copy.deepcopy(catalog.observations['items']))
        for field in ('episodes', 'sessions', 'world_samples', 'views', 'bindings'):
            assert not (set(truth[field]) & set(catalog.supervision[field]))
            truth[field].update(copy.deepcopy(catalog.supervision[field]))
        for key, value in catalog.assets.items():
            assert key not in assets or assets[key] == value
            assets[key] = copy.deepcopy(value)
    return modules['dm55_catalog'].Catalog(observations, truth, assets)


def run(project, package):
    modules, audit = bind(project, package)
    io = modules['dm55_io']
    results = []

    def check(label, body):
        started = time.perf_counter()
        body()
        results.append({'test': label, 'passed': True, 'elapsed_seconds': time.perf_counter() - started})

    def rejects(label, body):
        def rejected():
            try:
                body()
            except (ValueError, KeyError) as error:
                assert str(error)
                return
            raise AssertionError('Invalid fixture was accepted: ' + label)
        check(label, rejected)

    with tempfile.TemporaryDirectory(prefix='dm68-constructed-reader-test-') as directory:
        root = Path(directory)
        fixtures = [create_fixture(project, root, modules, name) for name in ('synchronous', 'cross_phase')]

        def execute(fixture):
            return audit.audit_catalog(root, fixture['case'], fixture['source'], fixture['captures'],
                                       fixture['summary'], fixture['plan'], modules)

        audited = []
        for fixture in fixtures:
            def accepted(fixture=fixture):
                catalog, store, supervisor, proof = execute(fixture)
                assert proof['observation_count'] == 30 and proof['subset_count'] == 192
                assert proof['lineage_tokens'] == fixture['case']['lineage_tokens']
                assert proof['split_assignment'] == 'unassigned'
                assert all(len(frame['subsets']) == 32 for frame in proof['frames'])
                assert all(frame['subsets'][0]['exposed_sample_count'] == 0
                           and frame['subsets'][0]['unsupported_sample_count'] == 414
                           and frame['subsets'][0]['contributing_observation_ids'] == []
                           and frame['subsets'][0]['complete_pose_sha256'] == frame['complete_pose_sha256']
                           for frame in proof['frames'])
                audited.append((catalog, store, supervisor, proof))
            check(fixture['case']['name'] + '_actual_capture_references_constructed_masks', accepted)

        fixture = fixtures[0]
        altered = copy.deepcopy(fixture)
        altered['case']['lineage_tokens'] = [token for token in altered['case']['lineage_tokens']
                                            if token != fixture['case']['lineage_tokens'][1]]
        rejects('parent_ancestry_cannot_be_removed_by_case_metadata', lambda: execute(altered))

        row = fixture['summary']['samples'][0]
        ev_path = root / row['evidence_file']
        for label, mutate in (
            ('unknown_surface_state_rejected', lambda ev: next(iter(ev['views'].values()))['surface_samples']
                [next(iter(fixture['plan']['samples']))].update(state='fabricated_visibility')),
            ('missing_joint_target_rejected', lambda ev: next(iter(ev['views'].values()))['joint_queries'].pop()),
            ('wrong_recording_sample_rejected', lambda ev: next(iter(ev['views'].values()))['joint_queries'][0]
                ['recording_sample'].update(source_sample_index=777)),
        ):
            ev = io.strict(ev_path.read_bytes())
            mutate(ev)
            altered = copy.deepcopy(fixture)
            raw = io.encoded(ev)
            altered['summary']['samples'][0]['evidence_sha256'] = io.digest(raw)
            with changed(ev_path, raw), changed(root / fixture['case']['work'] / 'measurements.json',
                                               io.encoded(altered['summary'])):
                rejects(label, lambda altered=altered: execute(altered))

        altered = copy.deepcopy(fixture)
        moved = altered['captures'][1]['annotations']
        first = str(fixture['case']['source_frames'][0])
        second = str(fixture['case']['source_frames'][1])
        moved['camera_samples'][first] = copy.deepcopy(moved['camera_samples'][second])
        ann_path = root / altered['captures'][1]['annotation_path']
        with changed(ann_path, io.encoded(moved)):
            rejects('moving_calibration_cannot_be_substituted_across_time', lambda: execute(altered))

        image_path = root / fixture['captures'][0]['annotations']['images'][0]['path']
        with changed(image_path, image_path.read_bytes() + b'constructed corruption'):
            rejects('actual_png_byte_change_detected', lambda: execute(fixture))

        catalog, store, supervisor, proof = audited[0]
        oid = proof['frames'][0]['views'][0]['observation_id']
        other_time = proof['frames'][1]['views'][1]['observation_id']
        rejects('cross_time_coverage_rejected', lambda: supervisor.coverage([oid, other_time]))
        rejects('duplicate_current_view_rejected', lambda: supervisor.coverage([oid, oid]))
        rejects('empty_coverage_requires_explicit_world', lambda: supervisor.coverage([]))
        other_case = audited[1][3]['frames'][0]['views'][0]['observation_id']
        rejects('other_scene_cannot_enter_case_supervisor', lambda: supervisor.coverage([oid, other_case]))
        combined = merge_test_catalogs([row[0] for row in audited], modules)
        rejects('equal_clock_separate_scenes_cannot_form_group', lambda: combined.group([oid, other_case]))
        assignments = {key: 'train' if key in audited[0][0].by_id else 'test' for key in combined.by_id}
        rejects('related_performances_cannot_cross_splits',
                lambda: modules['dm55_catalog'].validate_splits(combined, assignments))
        check('related_performances_remain_unassigned', lambda: modules['dm55_catalog'].validate_splits(
            combined, {key: 'unassigned' for key in combined.by_id}))

    return {
        'schema': 'dancemotion.step68.constructed_catalog_tests.v1',
        'status': 'CONSTRUCTED_CATALOG_BOUNDARY_TESTS_PASSED',
        'tests_passed': len(results), 'tests': results,
        'test_sha256': io.file_hash(Path(__file__)),
        'audit_sha256': io.file_hash(Path(audit.__file__)),
        'actual_source_inputs': 'Original Step67 scene manifests, capture annotations and 60 PNG files.',
        'constructed_inputs': '414 material addresses and arbitrary seven-state masks; complete query-reference rows.',
        'native_measurement_verified': False, 'native_engine_executed': False,
        'scope': 'Reader, reference, complete-target, current-view contributor and lineage boundaries only.',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True, type=Path)
    parser.add_argument('--package', type=Path, default=Path(__file__).resolve().parent.parent / 'step68_package')
    parser.add_argument('--results', type=Path)
    args = parser.parse_args()
    project, package = args.project.expanduser().resolve(), args.package.expanduser().resolve()
    if args.results:
        output = args.results.expanduser().absolute()
        assert not output.exists() and not output.is_symlink(), 'Results output must be new'
        assert not output.resolve().is_relative_to(package), 'Test output may not mutate the package'
    result = run(project, package)
    raw = (json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    if args.results:
        with output.open('xb') as stream:
            stream.write(raw)
    else:
        sys.stdout.buffer.write(raw)


if __name__ == '__main__':
    main()
