"""Bind new fixed-camera captures to the existing image/target/coverage APIs.

This module assigns identities and source references. It does not render,
project, intersect geometry, infer poses, or replace the Step55/59 readers.
"""
from __future__ import annotations

import copy
from dataclasses import fields
import hashlib
from itertools import combinations, permutations
import json
import math
from pathlib import Path


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _encoded(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _digest(value):
    return hashlib.sha256(_encoded(value)).hexdigest()


def _same(a, b):
    return _encoded(a) == _encoded(b)


def identity_rows(source, annotations, modules):
    """Return stable world/view/observation rows before writing measurements.

Requires dm55_io and dm55_adapter from the installed, hash-bound runtime.
The new experiment uses the existing static-camera capture profile. Its full
canonical states and image labels must retain every source actor and joint.
"""
    io = modules['dm55_io']
    episode_id = modules['dm55_adapter'].world_identity(source)
    _require(annotations['source_fps'] == source['fps'], 'Capture/source clocks differ')
    _require('cameras' in annotations and 'camera_samples' not in annotations,
             'This experiment requires the retained fixed-camera capture profile')
    cameras = annotations['camera_order']
    _require(isinstance(cameras, list) and cameras and len(cameras) == len(set(cameras))
             and set(cameras) == set(annotations['cameras']), 'Camera inventory is incomplete or duplicated')
    names = annotations['joint_names']
    _require(isinstance(names, list) and names and len(names) == len(set(names)), 'Canonical joint names are incomplete')
    provenance = annotations['recording_instances']
    for key in ('recordings', 'instances', 'clock_policy', 'placement', 'interaction'):
        _require(_same(provenance[key], source['motion'][key]), 'Capture recording provenance differs: ' + key)
    recordings = provenance['recordings']
    _require(isinstance(recordings, dict) and recordings, 'Missing source recording lineage')
    lineage = sorted({token for recording in recordings.values() for token in (
        'recording:' + recording['canonical_sha256'], 'experiment:' + recording['source_report_sha256'])})
    # Appearance is a session property. It cannot alter the physical episode ID.
    session_id = io.object_id('session', [episode_id, source['stage']['lighting']])
    frames = annotations['frames']
    _require(isinstance(frames, list) and frames, 'Missing captured world samples')
    by_frame = {}
    for truth in frames:
        f = truth['source_frame']
        index = truth['source_sample_index']
        _require(type(f) is int and f > 0 and f not in by_frame, 'Duplicate/invalid source frame')
        _require(type(index) is int and 0 <= index < len(source['frames']), 'Invalid canonical sample address')
        original = source['frames'][index]
        _require(original['frame'] == f and _same(original['time_seconds'], truth['time_seconds']),
                 'Capture world time does not reference its original source sample')
        _require(type(truth['time_seconds']) in (float, int) and math.isfinite(truth['time_seconds']),
                 'Invalid captured timestamp')
        people = truth['people']
        ids = [person['id'] for person in people]
        originals = {person['id']: person for person in original['people']}
        _require(ids and len(ids) == len(set(ids)) and set(ids) == set(originals), 'Complete actor targets were dropped or duplicated')
        for person in people:
            _require(_same(person['canonical_state'], originals[person['id']]), 'Captured canonical state changed')
            _require(set(person['joints_world_m']) == set(names), 'Complete joint targets were dropped')
        by_frame[f] = {'world_id': io.object_id('world', [episode_id, index]),
                       'truth': copy.deepcopy(truth), 'views': []}
    _require(sorted(by_frame) == sorted(annotations['selected_source_frames']), 'Selected frame inventory differs')
    pairs = set()
    observation_ids = set()
    for image in annotations['images']:
        f, camera_id = image['source_frame'], image['camera_id']
        key = (f, camera_id)
        _require(f in by_frame and camera_id in cameras and key not in pairs, 'Duplicate or foreign image/world/camera')
        pairs.add(key)
        frame = by_frame[f]
        _require(_same(image['time_seconds'], frame['truth']['time_seconds']), 'Image clock differs from world target')
        ids = [person['id'] for person in image['people']]
        _require(len(ids) == len(set(ids)) and set(ids) == {p['id'] for p in frame['truth']['people']},
                 'Image projection labels dropped or duplicated an actor')
        _require(all(set(person['joints']) == set(names) for person in image['people']), 'Image labels dropped a canonical joint')
        stream_id = io.object_id('stream', [session_id, camera_id])
        oid = io.object_id('obs', [stream_id, image['time_seconds'], image['file']['sha256']])
        _require(oid not in observation_ids, 'Duplicate observation identity')
        observation_ids.add(oid)
        frame['views'].append({'id': io.object_id('view', [frame['world_id'], camera_id]),
                               'observation_id': oid, 'camera_id': camera_id,
                               'camera': copy.deepcopy(annotations['cameras'][camera_id]),
                               'image': copy.deepcopy(image)})
    _require(pairs == {(frame, camera) for frame in by_frame for camera in cameras}, 'Missing actual camera observation')
    result_frames = []
    for f in sorted(by_frame):
        frame = by_frame[f]
        frame['views'].sort(key=lambda view: view['camera_id'])
        result_frames.append(frame)
    return {'episode_id': episode_id, 'session_id': session_id, 'lineage_tokens': lineage,
            'camera_ids': sorted(cameras), 'frames': result_frames}


def build_catalog(root, source, annotations, modules, measurements, paths):
    """Build existing Catalog/Store/Supervisor from already-written evidence.

paths has source, annotation, plan, measurements. The measurement summary has
samples rows containing source_frame, evidence_file, evidence_sha256. All paths
are project-relative and all referenced bytes are hashed before registration.
"""
    root = Path(root).resolve()
    io = modules['dm55_io']
    _require(set(paths) == {'source', 'annotation', 'plan', 'measurements'}, 'Unexpected catalog source path contract')
    rows = identity_rows(source, annotations, modules)
    _require(annotations['source_manifest'] == paths['source'], 'Capture belongs to a different canonical source')
    assets = {}
    by_path = {}

    def asset(relative, kind='supervision_source', expected=None):
        h = io.file_hash(io.safe(root, relative))
        _require(expected is None or h == expected, 'Declared artifact bytes changed: ' + relative)
        aid = io.object_id('asset', [relative, h])
        value = {'path': relative, 'sha256': h, 'kind': kind}
        if relative in by_path:
            _require(by_path[relative] == aid and assets[aid] == value, 'Artifact identity or role changed')
        assets[aid] = value
        by_path[relative] = aid
        return aid

    def ref(relative, pointer=''):
        return {'asset_id': asset(relative), 'pointer': pointer}

    for key, expected in (('source', source), ('annotation', annotations), ('measurements', measurements)):
        actual = io.strict(io.safe(root, paths[key]).read_bytes())
        _require(_same(actual, expected), 'Passed metadata differs from saved bytes: ' + paths[key])
    material = io.strict(io.safe(root, paths['plan']).read_bytes())
    _require(material.get('schema') == 'dancemotion.material_surface_probe_plan.v1'
             and bool(material.get('samples')), 'Missing persistent material sample plan')
    plan_ref = ref(paths['plan'])
    samples = measurements['samples']
    by_measurement = {row['source_frame']: row for row in samples}
    _require(len(by_measurement) == len(samples)
             and set(by_measurement) == {row['truth']['source_frame'] for row in rows['frames']},
             'Measurement frame inventory differs from actual captures')
    episode = {'source_scene': ref(paths['source']),
               'recording_provenance': ref(paths['annotation'], '/recording_instances'),
               'lineage_tokens': rows['lineage_tokens'],
               'leakage_group_id': io.object_id('lineage', rows['lineage_tokens']),
               'split_assignment': 'unassigned'}
    truth = {'schema': 'dancemotion.observation_supervision.v1',
             'episodes': {rows['episode_id']: episode}, 'world_samples': {}, 'views': {},
             'sessions': {rows['session_id']: {'episode_id': rows['episode_id'],
                         'appearance_label': 'retained_source_lighting',
                         'source_annotations': ref(paths['annotation'])}}, 'bindings': {},
             'source_acceptance': {'capture_annotations': ref(paths['annotation']),
                                   'attribution_measurements': ref(paths['measurements'])},
             'meaning': 'Complete simulator targets and measured per-camera references; no learned inference.'}
    frame_indices = {frame['source_frame']: i for i, frame in enumerate(annotations['frames'])}
    image_indices = {(image['source_frame'], image['camera_id']): i for i, image in enumerate(annotations['images'])}
    observations = []
    for frame in rows['frames']:
        f, wid = frame['truth']['source_frame'], frame['world_id']
        fi = frame_indices[f]
        world = {'episode_id': rows['episode_id'], 'source_frame': f,
                 'timestamp_s': frame['truth']['time_seconds'],
                 'source_state_ref': ref(paths['source'], '/frames/' + str(frame['truth']['source_sample_index'])),
                 'joint_truth_ref': ref(paths['annotation'], '/frames/' + str(fi) + '/people')}
        truth['world_samples'][wid] = world
        measurement = by_measurement[f]
        evidence_path = measurement['evidence_file']
        asset(evidence_path, expected=measurement['evidence_sha256'])
        evidence = io.strict(io.safe(root, evidence_path).read_bytes())
        _require(evidence.get('schema') == 'dancemotion.oracle_view_evidence.v1'
                 and evidence.get('world_sample_id') == wid and evidence.get('source_frame') == f
                 and _same(evidence.get('time_seconds'), frame['truth']['time_seconds']),
                 'Measurement evidence belongs to a different world sample')
        _require(set(evidence['views']) == {view['id'] for view in frame['views']}, 'Measurement view inventory differs')
        target_joint_count = sum(len(person['joints_world_m']) for person in frame['truth']['people'])
        for view in frame['views']:
            vid, oid, camera_id, image = view['id'], view['observation_id'], view['camera_id'], view['image']
            record = evidence['views'][vid]
            _require(record.get('observation_id') == oid and record.get('camera_id') == camera_id,
                     'Measurement observation or camera identity was substituted')
            _require(len(record['joint_queries']) == target_joint_count
                     and set(record['surface_samples']) == set(material['samples']), 'Incomplete per-view measurements')
            prefix = '/views/' + io.token(vid)
            truth['views'][vid] = {
                'world_sample_id': wid, 'source_camera_id': camera_id,
                'camera_sample_ref': ref(paths['annotation'], '/cameras/' + io.token(camera_id)),
                'projected_labels_ref': ref(paths['annotation'], '/images/' + str(image_indices[(f, camera_id)]) + '/people'),
                'surface_queries_ref': ref(evidence_path, prefix + '/joint_queries'),
                'surface_query_indices': list(range(target_joint_count)),
                'surface_measurement_status': 'measured_first_surface',
                'surface_exposure_ref': ref(evidence_path, prefix), 'surface_probe_plan_ref': copy.deepcopy(plan_ref),
                'complete_pose_target_ref': copy.deepcopy(world['joint_truth_ref']),
                'completion_target_origin': 'simulator_truth_not_prediction',
                'joint_visibility_status': 'not_established_by_surface_exposure'}
            sid = io.object_id('stream', [rows['session_id'], camera_id])
            observations.append({'id': oid, 'stream_id': sid, 'timestamp_s': image['time_seconds'],
                                 'width': image['file']['width'], 'height': image['file']['height'],
                                 'image_asset_id': asset(image['path'], 'rgb_image', image['file']['sha256'])})
            truth['bindings'][oid] = {'view_id': vid, 'appearance_session_id': rows['session_id']}
    catalog = modules['dm55_catalog'].Catalog(
        {'schema': 'dancemotion.sensor_observations.v1', 'input_profile': modules['dm55_catalog'].PROFILE,
         'items': sorted(observations, key=lambda row: row['id'])}, truth, assets)
    store = io.Store(root, catalog.assets)
    supervisor = modules['dm59_supervision'].Supervisor(catalog, store, material)
    return catalog, store, supervisor


def audit_catalog(catalog, store, supervisor, design):
    """Check all 16 view selections per world and return attributable proof.

Exposure union is checked directly against the stored per-camera states. This
is a catalog/selection check, not another intersection algorithm or native run.
"""
    catalog.validate()
    store.recheck_all()
    before = _digest({'observations': catalog.observations, 'supervision': catalog.supervision})
    expected_ids = sorted(row['id'] for row in design['instances']['instances'])
    cameras = design['fixed_camera_order']
    _require(len(cameras) == 4 and len(set(cameras)) == 4, 'Step64 expects four distinct fixed cameras')
    worlds = catalog.supervision['world_samples']
    _require(sorted(world['source_frame'] for world in worlds.values()) == design['source_frames'], 'Catalog world inventory differs from design')
    _require(len(catalog.by_id) == design['expected_counts']['new_native_rgb_images'], 'Catalog image count differs')
    plan = supervisor.plan
    _require(len(plan['samples']) == design['expected_counts']['persistent_surface_samples'], 'Material sample count differs')
    for witness in design['witnesses']:
        _require(witness['sample_id'] in plan['samples']
                 and _same(plan['samples'][witness['sample_id']], witness['material_address']), 'Locked material witness address changed')
    lineages = sorted({token for episode in catalog.supervision['episodes'].values() for token in episode['lineage_tokens']})
    _require(len([value for value in lineages if value.startswith('experiment:')]) == 1, 'Related performances lost their shared experiment lineage')
    _require(all(episode['split_assignment'] == 'unassigned' for episode in catalog.supervision['episodes'].values()),
             'This experiment must not invent a training/test assignment')
    sensor_fields = {'observation_token', 'stream_token', 'timestamp_s', 'width', 'height', 'png_bytes'}
    result_frames = []
    rejection_proofs = []

    def rejected(label, function):
        try:
            function()
        except ValueError as error:
            rejection_proofs.append({'case': label, 'rejected': True, 'error_type': type(error).__name__})
        else:
            raise ValueError('Invalid selection unexpectedly accepted: ' + label)

    _require(catalog.inputs(store, []) == (), 'Empty selection invented a sensor observation')
    rejected('empty_synchronous_group', lambda: catalog.group([]))
    rejected('unknown_observation', lambda: supervisor.coverage(['obs_not_in_this_catalog']))
    for wid, world in sorted(worlds.items(), key=lambda item: item[1]['source_frame']):
        f = world['source_frame']
        by_camera = {}
        for oid, binding in catalog.supervision['bindings'].items():
            view = catalog.supervision['views'][binding['view_id']]
            if view['world_sample_id'] == wid:
                _require(view['source_camera_id'] not in by_camera, 'Duplicate camera observation for world')
                by_camera[view['source_camera_id']] = oid
        _require(set(by_camera) == set(cameras), 'Incomplete fixed-camera observations')
        complete = store.resolve(world['joint_truth_ref'])
        _require(sorted(person['id'] for person in complete) == expected_ids, 'Complete target lost a dancer')
        _require(sum(len(person['joints_world_m']) for person in complete)
                 == design['expected_counts']['joint_targets_per_world_timestamp'], 'Complete target lost joints')
        target_digest = _digest(complete)
        views = {}
        witness_rows = []
        for camera_id in cameras:
            oid = by_camera[camera_id]
            target = supervisor.target(oid)
            _require(target['origin'] == 'simulator_truth_not_prediction'
                     and _same(target['complete_pose'], complete), 'View selection changed the complete target')
            record = target['view_evidence']
            _require(record['observation_id'] == oid and record['camera_id'] == camera_id,
                     'Per-camera evidence identity differs from selected observation')
            views[oid] = record
            for witness in design['witnesses']:
                sid = witness['sample_id']
                expected = witness['required_native_records'][str(f)][camera_id]
                measured = record['surface_samples'][sid]
                owner = measured['hit']['owner_id'] if measured['hit'] is not None else None
                _require(measured['state'] == expected['state'] and owner == expected['first_owner_id'],
                         'Locked native witness state or first owner differs: ' + witness['label'])
                witness_rows.append({'label': witness['label'], 'sample_id': sid,
                                     'camera_id': camera_id, 'observation_id': oid,
                                     'state': measured['state'], 'first_owner_id': owner,
                                     'target_owner_id': witness['material_address']['owner_id']})
        subsets = []
        for size in range(len(cameras) + 1):
            for chosen in combinations(cameras, size):
                ids = [by_camera[camera] for camera in chosen]
                coverage = supervisor.coverage(ids, world_sample_id=wid)
                expected_witnesses = {sid: sorted(oid for oid in ids
                    if views[oid]['surface_samples'][sid]['state'] == 'exposed_sample') for sid in plan['samples']}
                _require(coverage['sample_witnesses'] == expected_witnesses, 'Selected-camera exposure provenance differs')
                _require(sorted(coverage['unsupported_sample_ids']) == sorted(sid for sid, values in expected_witnesses.items() if not values),
                         'Unsupported sample set differs from actual selected-camera evidence')
                unresolved = sorted(sid for sid, values in expected_witnesses.items() if not values
                                    and any(views[oid]['surface_samples'][sid]['state'] == 'boundary_unresolved' for oid in ids))
                _require(sorted(coverage['boundary_unresolved_sample_ids']) == unresolved, 'Boundary uncertainty was collapsed')
                _require(coverage['complete_pose_target_ref'] == world['joint_truth_ref']
                         and _same(store.resolve(coverage['complete_pose_target_ref']), complete)
                         and coverage['complete_target_retained'] is True
                         and coverage['learned_fusion'] is False and coverage['joint_positions_become_observed'] is False,
                         'Coverage altered complete targets or claimed inferred observations')
                permutation_count = 0
                for permuted in permutations(ids):
                    _require(_same(supervisor.coverage(permuted, world_sample_id=wid), coverage), 'Coverage depends on selection order')
                    permutation_count += 1
                sensor_inputs = catalog.inputs(store, ids)
                _require(len(sensor_inputs) == len(ids), 'Selection padded or dropped sensor inputs')
                input_proof = []
                for oid, value in zip(ids, sensor_inputs):
                    _require({field.name for field in fields(value)} == sensor_fields, 'Privileged fields entered sensor input')
                    row = catalog.by_id[oid]
                    png_hash = hashlib.sha256(value.png_bytes).hexdigest()
                    _require(value.observation_token == oid and value.stream_token == row['stream_id']
                             and value.timestamp_s == row['timestamp_s']
                             and (value.width, value.height) == (row['width'], row['height'])
                             and png_hash == catalog.assets[row['image_asset_id']]['sha256'], 'Sensor payload differs from selected image')
                    input_proof.append({'observation_id': oid, 'png_sha256': png_hash,
                                        'timestamp_s': value.timestamp_s})
                subsets.append({'selected_camera_ids': list(chosen), 'observation_ids': ids,
                                'coverage': coverage, 'coverage_sha256': _digest(coverage),
                                'complete_pose_sha256': target_digest, 'complete_person_ids': expected_ids,
                                'input_payloads': input_proof, 'permutations_checked': permutation_count,
                                'locked_sample_contributors': {w['sample_id']: expected_witnesses[w['sample_id']]
                                                               for w in design['witnesses']}})
        first_id = by_camera[cameras[0]]
        rejected('duplicate_observation_frame_' + str(f), lambda: supervisor.coverage([first_id, first_id]))
        others = [other for other in worlds if other != wid]
        if others:
            rejected('wrong_world_frame_' + str(f), lambda: supervisor.coverage([first_id], world_sample_id=others[0]))
            other_id = next(oid for oid in catalog.by_id
                if catalog.supervised(oid)['view']['world_sample_id'] == others[0]
                and catalog.supervised(oid)['view']['source_camera_id'] == cameras[1])
            rejected('cross_time_frame_' + str(f), lambda: supervisor.coverage([first_id, other_id]))
        result_frames.append({'source_frame': f, 'world_sample_id': wid, 'timestamp_s': world['timestamp_s'],
                              'complete_pose_sha256': target_digest, 'complete_person_ids': expected_ids,
                              'joint_target_count': sum(len(person['joints_world_m']) for person in complete),
                              'locked_per_camera_records': witness_rows, 'subsets': subsets})
    store.recheck_all()
    _require(before == _digest({'observations': catalog.observations, 'supervision': catalog.supervision}),
             'Selection changed catalog observations or supervision')
    return {'schema': 'dancemotion.step64.catalog_coverage_proof.v1',
            'status': 'THREE_PERSON_CATALOG_COVERAGE_VERIFIED', 'frame_count': len(result_frames),
            'observation_count': len(catalog.by_id), 'subset_count': sum(len(row['subsets']) for row in result_frames),
            'permutations_checked': sum(item['permutations_checked'] for row in result_frames for item in row['subsets']),
            'sensor_input_fields': sorted(sensor_fields), 'calibration_in_model_inputs': False,
            'empty_inputs_are_empty': True, 'complete_targets_preserved': True,
            'catalog_metadata_unchanged': True, 'lineage_tokens': lineages, 'split_assignment': 'unassigned',
            'rejected_invalid_selections': rejection_proofs, 'frames': result_frames,
            'limits': ['Stored geometric states were used without a new intersection algorithm.',
                       'Coverage is sparse material-sample support, not recovered pose or learned fusion.',
                       'This catalog audit does not itself establish native rendering or image detectability.']}
