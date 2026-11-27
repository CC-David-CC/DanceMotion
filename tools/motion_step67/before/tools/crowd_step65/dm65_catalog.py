"""Reference adapter for fixed and sampled native captures; inherited readers.

This module joins authoritative artifacts. It never projects geometry, traces a
ray, renders an image, estimates a pose, or carries old coverage into a new time.
"""
from __future__ import annotations

import copy
from dataclasses import fields
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path


def _require(value, message):
    if not value:
        raise ValueError(message)


def _encoded(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _same(a, b):
    return _encoded(a) == _encoded(b)


def _digest(value):
    return hashlib.sha256(_encoded(value)).hexdigest()


def _camera_pointer(annotations, frame, camera, modules):
    token = modules['dm55_io'].token(camera)
    if annotations['schema'] == modules['capture_cameras'].CAPTURE_SCHEMA:
        return '/camera_samples/' + str(frame) + '/' + token
    return '/cameras/' + token


def identity_rows(source, captures, modules):
    """Join actual camera samples by original frame, retaining their file addresses.

Each capture is {'annotation_path': project_relative, 'annotations': document}.
The ordinary fixed and sampled-camera profiles share exactly one identity model.
"""
    _require(isinstance(captures, list) and captures, 'Missing native capture documents')
    io, cams = modules['dm55_io'], modules['capture_cameras']
    episode = modules['dm55_adapter'].world_identity(source)
    session = io.object_id('session', [episode, source['stage']['lighting']])
    motion = source['motion']
    recordings = motion['recordings']
    lineage = sorted({token for item in recordings.values() for token in (
        'recording:' + item['canonical_sha256'], 'experiment:' + item['source_report_sha256'])})
    by_frame, cameras, paths, observation_ids, pairs = {}, set(), set(), set(), set()
    common_names = common_frames = common_render = None
    for capture in sorted(captures, key=lambda item: item['annotation_path']):
        _require(set(capture) == {'annotation_path', 'annotations'}, 'Unexpected capture adapter fields')
        path, ann = capture['annotation_path'], capture['annotations']
        _require(isinstance(path, str) and path not in paths, 'Duplicate annotation source')
        paths.add(path)
        _require(ann['schema'] in (modules['capture_core'].SCHEMA, cams.CAPTURE_SCHEMA), 'Unsupported native capture profile')
        _require(ann['source_fps'] == source['fps'], 'Capture/source clocks differ')
        for key in ('recordings', 'instances', 'clock_policy', 'placement', 'interaction'):
            _require(_same(ann['recording_instances'][key], motion[key]), 'Capture recording provenance differs: ' + key)
        names, selected, order = ann['joint_names'], ann['selected_source_frames'], ann['camera_order']
        _require(isinstance(names, list) and len(names) == len(set(names)) == 32, 'Expected all 32 canonical joint names')
        _require(isinstance(selected, list) and selected == sorted(set(selected)) and selected, 'Invalid capture frame inventory')
        _require(isinstance(order, list) and order and len(order) == len(set(order)), 'Duplicate or empty camera inventory')
        if common_names is None:
            common_names, common_frames, common_render = names, selected, ann['render_settings']
        _require(names == common_names and selected == common_frames, 'Capture joint/frame inventories differ')
        _require(_same(ann['render_settings'], common_render), 'Capture appearance or render interpretation differs')
        if ann['schema'] == cams.CAPTURE_SCHEMA:
            _require('cameras' not in ann and set(ann['camera_samples']) == {str(f) for f in selected},
                     'Sampled camera inventory missing or represented as fixed')
            _require(all(set(ann['camera_samples'][str(f)]) == set(order) for f in selected), 'Per-time camera inventory differs')
        else:
            _require('camera_samples' not in ann and set(ann['cameras']) == set(order), 'Fixed camera inventory differs')
        local_frames = {}
        for fi, truth in enumerate(ann['frames']):
            f, index = truth['source_frame'], truth['source_sample_index']
            _require(type(f) is int and f in selected and f not in local_frames, 'Duplicate or foreign world sample')
            _require(type(index) is int and 0 <= index < len(source['frames']), 'Invalid original source sample address')
            original = source['frames'][index]
            _require(original['frame'] == f and _same(original['time_seconds'], truth['time_seconds']), 'Original source time changed')
            _require(type(truth['time_seconds']) in (int, float) and math.isfinite(truth['time_seconds']), 'Invalid source clock')
            people = truth['people']; originals = {p['id']: p for p in original['people']}
            ids = [p['id'] for p in people]
            _require(len(ids) == len(set(ids)) and set(ids) == set(originals), 'Complete actor targets dropped or duplicated')
            for person in people:
                _require(_same(person['canonical_state'], originals[person['id']]), 'Captured canonical state changed')
                _require(set(person['joints_world_m']) == set(names), 'Complete target lost canonical joints')
            local_frames[f] = fi
            if f in by_frame:
                _require(_same(by_frame[f]['truth'], truth), 'Fixed and moving captures disagree on complete world truth')
            else:
                by_frame[f] = {'world_id': io.object_id('world', [episode, index]), 'truth': copy.deepcopy(truth), 'views': []}
        _require(set(local_frames) == set(selected), 'Missing captured world sample')
        local_pairs = set()
        for ii, image in enumerate(ann['images']):
            f, camera = image['source_frame'], image['camera_id']; pair = (f, camera)
            _require(f in local_frames and camera in order and pair not in pairs, 'Duplicate or foreign camera observation')
            pairs.add(pair); local_pairs.add(pair); cameras.add(camera)
            frame = by_frame[f]; truth = frame['truth']
            _require(_same(image['time_seconds'], truth['time_seconds']), 'Image/world timestamp differs')
            ids = [p['id'] for p in image['people']]
            _require(len(ids) == len(set(ids)) and set(ids) == {p['id'] for p in truth['people']}, 'Image labels dropped an actor')
            _require(all(set(p['joints']) == set(names) for p in image['people']), 'Image labels dropped a canonical joint')
            stream = io.object_id('stream', [session, camera])
            oid = io.object_id('obs', [stream, image['time_seconds'], image['file']['sha256']])
            _require(oid not in observation_ids, 'Duplicate observation identity'); observation_ids.add(oid)
            frame['views'].append({'id': io.object_id('view', [frame['world_id'], camera]),
                'observation_id': oid, 'camera_id': camera,
                'camera': copy.deepcopy(cams.camera_at(ann, f, camera)), 'image': copy.deepcopy(image),
                'annotation_path': path, 'image_index': ii, 'frame_index': local_frames[f],
                'camera_pointer': _camera_pointer(ann, f, camera, modules)})
        _require(local_pairs == {(f, camera) for f in selected for camera in order}, 'Missing actual camera observation')
    _require(pairs == {(f, camera) for f in by_frame for camera in cameras}, 'Incomplete joined camera/time grid')
    frames = [by_frame[f] for f in sorted(by_frame)]
    for frame in frames:
        frame['views'].sort(key=lambda item: item['camera_id'])
    return {'episode_id': episode, 'session_id': session, 'lineage_tokens': lineage,
            'camera_ids': sorted(cameras), 'frames': frames}


def build_catalog(root, source, captures, modules, measurements, paths):
    """Bind real file references, then construct unchanged Catalog/Store/Supervisor."""
    root, io = Path(root).resolve(), modules['dm55_io']
    _require(set(paths) == {'source', 'plan', 'measurements'}, 'Unexpected catalog source path contract')
    rows = identity_rows(source, captures, modules)
    assets, by_path = {}, {}

    def asset(relative, kind='supervision_source', expected=None):
        h = io.file_hash(io.safe(root, relative))
        _require(expected is None or h == expected, 'Declared artifact bytes changed: ' + relative)
        aid = io.object_id('asset', [relative, h]); value = {'path': relative, 'sha256': h, 'kind': kind}
        _require(relative not in by_path or (by_path[relative] == aid and assets[aid] == value), 'Artifact role/identity changed')
        by_path[relative] = aid; assets[aid] = value
        return aid

    def ref(relative, pointer=''):
        return {'asset_id': asset(relative), 'pointer': pointer}

    for path, expected in [(paths['source'], source), (paths['measurements'], measurements)] + [
            (item['annotation_path'], item['annotations']) for item in captures]:
        _require(_same(io.strict(io.safe(root, path).read_bytes()), expected), 'Passed metadata differs from saved bytes: ' + path)
    for capture in captures:
        _require(capture['annotations']['source_manifest'] == paths['source'], 'Capture belongs to another canonical source')
    material = io.strict(io.safe(root, paths['plan']).read_bytes())
    _require(material.get('schema') == 'dancemotion.material_surface_probe_plan.v1' and material.get('samples'), 'Missing material sample plan')
    material_ref = ref(paths['plan'])
    samples = measurements['samples']; by_measurement = {r['source_frame']: r for r in samples}
    _require(len(samples) == len(by_measurement) and set(by_measurement) == {r['truth']['source_frame'] for r in rows['frames']},
             'Measurement frame inventory differs')
    capture_refs = [ref(item['annotation_path']) for item in sorted(captures, key=lambda item: item['annotation_path'])]
    truth = {'schema': 'dancemotion.observation_supervision.v1',
        'episodes': {rows['episode_id']: {'source_scene_ref': ref(paths['source']), 'lineage_tokens': rows['lineage_tokens'], 'split_assignment': 'unassigned'}},
        'sessions': {rows['session_id']: {'episode_id': rows['episode_id'], 'appearance_label': 'retained_source_lighting', 'source_annotations': capture_refs}},
        'world_samples': {}, 'views': {}, 'bindings': {},
        'source_acceptance': {'native_capture_annotations': capture_refs, 'crowd_measurements': ref(paths['measurements'])},
        'meaning': 'Complete simulator targets and measured material-point evidence; no learned association.'}
    observations = []
    states = modules['dm59_measure'].STATES
    for frame in rows['frames']:
        t, wid = frame['truth'], frame['world_id']; f = t['source_frame']; first = frame['views'][0]
        world = {'episode_id': rows['episode_id'], 'source_frame': f, 'timestamp_s': t['time_seconds'],
            'source_state_ref': ref(paths['source'], '/frames/' + str(t['source_sample_index'])),
            'joint_truth_ref': ref(first['annotation_path'], '/frames/' + str(first['frame_index']) + '/people')}
        truth['world_samples'][wid] = world
        measured = by_measurement[f]; evidence_path = measured['evidence_file']
        asset(evidence_path, expected=measured['evidence_sha256'])
        evidence = io.strict(io.safe(root, evidence_path).read_bytes())
        _require(evidence.get('schema') == 'dancemotion.oracle_view_evidence.v1' and evidence.get('world_sample_id') == wid
                 and evidence.get('source_frame') == f and _same(evidence.get('time_seconds'), t['time_seconds']),
                 'Measurement evidence belongs to a different world sample')
        _require(set(evidence['views']) == {v['id'] for v in frame['views']}, 'Measurement view inventory differs')
        people = {p['id']: p for p in t['people']}
        expected_joints = {(p['id'], joint) for p in t['people'] for joint in p['joints_world_m']}
        for view in frame['views']:
            vid, oid, camera, image = view['id'], view['observation_id'], view['camera_id'], view['image']
            record = evidence['views'][vid]; queries = record['joint_queries']
            _require(record.get('observation_id') == oid and record.get('camera_id') == camera, 'Measurement observation/camera identity was substituted')
            _require(len(queries) == len(expected_joints) and {(q['person_id'], q['joint']) for q in queries} == expected_joints,
                     'Incomplete or duplicated per-view joint measurements')
            projected = {p['id']: p['joints'] for p in image['people']}
            for q in queries:
                _require(q['source_frame'] == f and q['source_sample_index'] == t['source_sample_index']
                         and _same(q['time_seconds'], t['time_seconds']) and q['camera_id'] == camera
                         and _same(q['recording_sample'], people[q['person_id']].get('recording_sample'))
                         and _same(q['joint_world_m'], people[q['person_id']]['joints_world_m'][q['joint']])
                         and _same(q['original_projection'], projected[q['person_id']][q['joint']]),
                         'Joint measurement detached from original truth or camera projection')
            _require(set(record['surface_samples']) == set(material['samples']) and
                     all(value.get('state') in states for value in record['surface_samples'].values()), 'Incomplete/unknown material measurements')
            prefix = '/views/' + io.token(vid)
            truth['views'][vid] = {'world_sample_id': wid, 'source_camera_id': camera,
                'camera_sample_ref': ref(view['annotation_path'], view['camera_pointer']),
                'projected_labels_ref': ref(view['annotation_path'], '/images/' + str(view['image_index']) + '/people'),
                'surface_queries_ref': ref(evidence_path, prefix + '/joint_queries'), 'surface_query_indices': list(range(len(expected_joints))),
                'surface_measurement_status': 'measured_first_surface', 'surface_exposure_ref': ref(evidence_path, prefix),
                'surface_probe_plan_ref': copy.deepcopy(material_ref), 'complete_pose_target_ref': copy.deepcopy(world['joint_truth_ref']),
                'completion_target_origin': 'simulator_truth_not_prediction', 'joint_visibility_status': 'not_established_by_surface_exposure'}
            stream = io.object_id('stream', [rows['session_id'], camera])
            observations.append({'id': oid, 'stream_id': stream, 'timestamp_s': image['time_seconds'],
                'width': image['file']['width'], 'height': image['file']['height'],
                'image_asset_id': asset(image['path'], 'rgb_image', image['file']['sha256'])})
            truth['bindings'][oid] = {'view_id': vid, 'appearance_session_id': rows['session_id']}
    cat = modules['dm55_catalog'].Catalog({'schema': 'dancemotion.sensor_observations.v1',
        'input_profile': modules['dm55_catalog'].PROFILE, 'items': sorted(observations, key=lambda row: row['id'])}, truth, assets)
    store = io.Store(root, cat.assets)
    return cat, store, modules['dm59_supervision'].Supervisor(cat, store, material)


def _coverage_summary(coverage, plan, actor_ids):
    """Compact exact counts; the full checked contributor mapping remains hashed."""
    result = []
    unresolved = set(coverage['boundary_unresolved_sample_ids'])
    for actor in actor_ids:
        samples = [sid for sid, address in plan['samples'].items() if address['owner_id'] == actor]
        exposed = [sid for sid in samples if coverage['sample_witnesses'][sid]]
        result.append({'actor_id': actor, 'material_sample_count': len(samples), 'exposed_sample_count': len(exposed),
            'unsupported_sample_count': len(samples) - len(exposed),
            'boundary_unresolved_sample_count': sum(sid in unresolved for sid in samples),
            'contributing_observation_ids': sorted({oid for sid in samples for oid in coverage['sample_witnesses'][sid]})})
    return result


def audit_catalog(catalog, store, supervisor, design, modules):
    """Check all 32 current-view subsets and inherited causal delivery on five times."""
    catalog.validate(); store.recheck_all()
    before = _digest({'observations': catalog.observations, 'supervision': catalog.supervision})
    frames, cameras, actors = design['source_frames'], design['camera_order'], design['actor_ids']
    _require(len(frames) == 5 and frames == sorted(set(frames)), 'Expected five ordered original samples')
    _require(len(cameras) == len(set(cameras)) == 5 and len(actors) == len(set(actors)) == 10, 'Expected five streams and ten actors')
    fixed = list(modules['capture_core'].CAMERAS)
    _require(design['fixed_camera_order'] == fixed and set(fixed) < set(cameras), 'Fixed camera inventory changed')
    moving = next(camera for camera in cameras if camera not in fixed)
    _require(design['moving_camera']['id'] == moving and design['history_limit_samples_per_stream'] == 3,
             'Moving stream or retained-history contract changed')
    _require(len(catalog.by_id) == 25 and len(catalog.stream_ids) == 5, 'Incomplete native observation grid')
    worlds = catalog.supervision['world_samples']; plan = supervisor.plan
    counts = design['expected_counts']
    _require(counts['people'] == 10 and counts['world_timestamps'] == 5 and counts['new_native_rgb_images'] == 25
             and counts['joint_targets_per_world_timestamp'] == 320 and counts['persistent_surface_samples'] == len(plan['samples']),
             'Declared catalog or material inventory differs')
    _require(sorted(w['source_frame'] for w in worlds.values()) == frames, 'World sample inventory differs')
    _require({p['owner_id'] for p in plan['samples'].values()} == set(actors), 'Material plan lost an actor')
    lineages = sorted({token for episode in catalog.supervision['episodes'].values() for token in episode['lineage_tokens']})
    _require(len(catalog.supervision['episodes']) == len(catalog.supervision['sessions']) == 1 and
             len([token for token in lineages if token.startswith('experiment:')]) == 1,
             'Crowd views must retain one related physical experiment lineage')
    _require(all(ep['split_assignment'] == 'unassigned' for ep in catalog.supervision['episodes'].values()), 'Unexpected training/test split')
    sensor_fields = {'observation_token', 'stream_token', 'timestamp_s', 'width', 'height', 'png_bytes'}
    _require(catalog.inputs(store, []) == (), 'Empty selection invented an observation')
    result_frames, by_time, stream_by_camera = [], {}, {}
    for wid, world in sorted(worlds.items(), key=lambda item: item[1]['source_frame']):
        f, t = world['source_frame'], world['timestamp_s']
        by_camera = {catalog.supervised(oid)['view']['source_camera_id']: oid for oid in catalog.by_id
                     if catalog.supervised(oid)['world_sample']['source_frame'] == f}
        _require(set(by_camera) == set(cameras), 'Missing current camera observations')
        complete = store.resolve(world['joint_truth_ref']); target_hash = _digest(complete)
        _require(sorted(p['id'] for p in complete) == sorted(actors) and all(len(p['joints_world_m']) == 32 for p in complete),
                 'Complete target lost one of ten actors or 32 joints')
        joint_names = set(complete[0]['joints_world_m'])
        _require(all(set(p['joints_world_m']) == joint_names for p in complete), 'Actors disagree on canonical joint inventory')
        original = store.resolve(world['source_state_ref'])
        _require([p['canonical_state'] for p in complete] == original['people'] and original['frame'] == f
                 and _same(original['time_seconds'], t), 'World target detached from original recorded state')
        records, view_proofs = {}, []
        for camera in cameras:
            oid = by_camera[camera]; s = catalog.supervised(oid); v = s['view']; target = supervisor.target(oid)
            _require(target['origin'] == 'simulator_truth_not_prediction' and _same(target['complete_pose'], complete), 'Camera selection changed complete truth')
            r = target['view_evidence']; records[oid] = r
            _require(r['observation_id'] == oid and r['camera_id'] == camera, 'Cross-camera evidence substituted')
            _require(_same(store.resolve(v['surface_probe_plan_ref']), plan), 'Material plan reference changed')
            cref, pref = v['camera_sample_ref'], v['projected_labels_ref']
            _require(cref['asset_id'] == pref['asset_id'], 'Calibration and labels refer to different native captures')
            ann = store.resolve({'asset_id': cref['asset_id'], 'pointer': ''})
            _require(cref['pointer'] == _camera_pointer(ann, f, camera, modules), 'Wrong per-time camera reference')
            expected_camera = modules['capture_cameras'].camera_at(ann, f, camera)
            _require(_same(target['camera_supervision'], expected_camera), 'Resolved camera value differs from native time sample')
            pieces = pref['pointer'].split('/')
            _require(len(pieces) == 4 and pieces[1] == 'images' and pieces[2].isdigit() and pieces[3] == 'people', 'Invalid original projected-label address')
            image = ann['images'][int(pieces[2])]
            _require(image['source_frame'] == f and image['camera_id'] == camera and _same(image['time_seconds'], t), 'Projection reference belongs to another camera/time')
            inputs = catalog.inputs(store, [oid]); _require(len(inputs) == 1, 'Missing actual sensor input'); inp = inputs[0]
            row = catalog.by_id[oid]; png_hash = hashlib.sha256(inp.png_bytes).hexdigest()
            _require({field.name for field in fields(inp)} == sensor_fields, 'Privileged field entered sensor input')
            _require(inp.observation_token == oid and inp.stream_token == row['stream_id'] and inp.timestamp_s == t
                     and (inp.width, inp.height) == (row['width'], row['height']) and
                     png_hash == image['file']['sha256'] == catalog.assets[row['image_asset_id']]['sha256'], 'Sensor payload differs from actual image')
            _require(camera not in stream_by_camera or stream_by_camera[camera] == row['stream_id'], 'Persistent stream identity changed')
            stream_by_camera[camera] = row['stream_id']
            view_proofs.append({'camera_id': camera, 'observation_id': oid, 'stream_id': row['stream_id'],
                'png_sha256': png_hash, 'camera_sample_ref': copy.deepcopy(cref), 'camera_sha256': _digest(expected_camera),
                'complete_pose_sha256': target_hash, 'view_evidence_sha256': _digest(r)})
        subsets = []
        for size in range(6):
            for selected in combinations(cameras, size):
                ids = [by_camera[c] for c in selected]
                coverage = supervisor.coverage(ids, world_sample_id=wid)
                expected = {sid: sorted(oid for oid in ids if records[oid]['surface_samples'][sid]['state'] == 'exposed_sample') for sid in plan['samples']}
                _require(coverage['sample_witnesses'] == expected, 'Incorrect current-view contributor mapping')
                unsupported = sorted(sid for sid, contributors in expected.items() if not contributors)
                uncertain = sorted(sid for sid in unsupported if any(records[oid]['surface_samples'][sid]['state'] == 'boundary_unresolved' for oid in ids))
                _require(sorted(coverage['unsupported_sample_ids']) == unsupported and sorted(coverage['boundary_unresolved_sample_ids']) == uncertain,
                         'Unsupported/unresolved sample membership changed')
                _require(coverage['complete_pose_target_ref'] == world['joint_truth_ref'] and coverage['complete_target_retained'] is True
                         and coverage['learned_fusion'] is False and coverage['joint_positions_become_observed'] is False,
                         'Coverage altered truth or claimed observed joints')
                _require(_same(supervisor.coverage(list(reversed(ids)), world_sample_id=wid), coverage), 'Coverage depends on input order')
                subsets.append({'selected_camera_ids': list(selected), 'observation_ids': ids,
                    'coverage_sha256': _digest(coverage), 'complete_pose_sha256': target_hash,
                    'per_actor': _coverage_summary(coverage, plan, actors)})
        item = {'source_frame': f, 'timestamp_s': t, 'world_sample_id': wid, 'complete_actor_ids': actors[:],
            'joint_target_count': 320, 'complete_pose_sha256': target_hash, 'views': view_proofs, 'subsets': subsets}
        result_frames.append(item); by_time[t] = item
    temporal = modules['dm56_temporal']; all_streams = [stream_by_camera[c] for c in cameras]
    specs = [('single_fixed', 'One fixed camera', [stream_by_camera[fixed[0]]]),
             ('fixed_four', 'Four fixed cameras', [stream_by_camera[c] for c in fixed]),
             ('all_five', 'All five cameras', all_streams)]
    scenarios = [{'id': ident, 'label': label, 'events': temporal.fixed_events(catalog, streams)} for ident, label, streams in specs]
    selections = design['availability_camera_selections']
    _require(selections == [cameras, fixed, [moving], [], cameras], 'Declared availability sequence changed')
    scenarios.append({'id': 'delivery_5_4_1_0_5', 'label': 'Delivered views: 5 → 4 → 1 → 0 → 5',
        'events': [{'timestamp_s': row['timestamp_s'], 'observation_ids': [view['observation_id'] for view in row['views'] if view['camera_id'] in chosen]}
                   for row, chosen in zip(result_frames, selections)]})
    traces = []
    for scenario in scenarios:
        reader = temporal.TemporalReader(catalog, store, max_history=3); histories = {}; packets = []
        for event in scenario['events']:
            packet = temporal.packet_metadata(reader.advance(event['timestamp_s'], event['observation_ids']))
            _require(set(packet['new_observation_ids']) == set(event['observation_ids']), 'Temporal reader invented/dropped current input')
            for oid in event['observation_ids']:
                sid = catalog.by_id[oid]['stream_id']; histories[sid] = (histories.get(sid, []) + [oid])[-3:]
            _require({h['stream_token'] for h in packet['histories']} == set(histories), 'Temporal reader reset or invented a history')
            for h in packet['histories']:
                expected = histories[h['stream_token']]
                _require(h['observation_ids'] == expected and h['newest_age_s'] == event['timestamp_s'] - catalog.by_id[expected[-1]]['timestamp_s'],
                         'History backfilled, leaked future input, or refreshed an old timestamp')
            frame = by_time[event['timestamp_s']]
            current = supervisor.coverage(event['observation_ids'], world_sample_id=frame['world_sample_id'])
            chosen = [c for c in cameras if any(v['camera_id'] == c and v['observation_id'] in event['observation_ids'] for v in frame['views'])]
            selected_proof = next(s for s in frame['subsets'] if s['selected_camera_ids'] == chosen)
            _require(_digest(current) == selected_proof['coverage_sha256'], 'Held history was counted as current coverage')
            packets.append({**packet, 'source_frame': frame['source_frame'], 'current_camera_ids': chosen,
                'current_coverage_sha256': _digest(current), 'complete_pose_sha256': frame['complete_pose_sha256'],
                'current_per_actor': selected_proof['per_actor']})
        traces.append({'id': scenario['id'], 'label': scenario['label'], 'history_limit': 3, 'packets': packets})
    store.recheck_all()
    _require(before == _digest({'observations': catalog.observations, 'supervision': catalog.supervision}), 'Reading changed observations or supervision')
    return {'schema': 'dancemotion.step65.catalog_coverage_proof.v1', 'status': 'TEN_PERSON_TEMPORAL_CATALOG_VERIFIED',
        'frame_count': 5, 'observation_count': 25, 'stream_count': 5, 'actor_count': 10, 'joint_targets_per_world': 320,
        'material_sample_count': len(plan['samples']), 'material_plan_sha256': _digest(plan),
        'subset_count': 160, 'temporal_reader_ticks': sum(len(s['packets']) for s in traces),
        'sensor_input_fields': sorted(sensor_fields), 'calibration_in_model_inputs': False,
        'complete_targets_preserved': True, 'current_coverage_excludes_history': True, 'catalog_metadata_unchanged': True,
        'lineage_tokens': lineages, 'split_assignment': 'unassigned', 'frames': result_frames, 'temporal_scenarios': traces,
        'limits': ['Primitive material-point counts are not visible skin/body area or anatomical-joint visibility.',
                   'Five saved samples do not establish continuous visibility or an exact transition time.',
                   'Delivery withholding is a declared reader test, not measured network loss.',
                   'All actors reuse two related source performances; no learned association or motion diversity claim.']}
