"""Audit current-view evidence through the existing Catalog and Supervisor.

One call owns one actual recorded scene and its material plan. The two Step67
scenes are separate episodes even when their source clocks contain equal times.
No geometry query, sensor conversion, history, or learned estimate belongs here.
"""
from __future__ import annotations

import copy
from collections import Counter
from dataclasses import fields
from itertools import combinations

from dm68_common import digest, encoded, require


SCHEMA = 'dancemotion.step68.surface_catalog_proof.v1'
STATUS = 'RECORDED_MOTION_SURFACE_CATALOG_VERIFIED'
SENSOR_FIELDS = frozenset(('observation_token', 'stream_token', 'timestamp_s',
                           'width', 'height', 'png_bytes'))


def _hash(value):
    return digest(encoded(value))


def _same(left, right):
    return encoded(left) == encoded(right)


def _asset_reference(catalog, reference, relative, pointer):
    require(set(reference) == {'asset_id', 'pointer'}
            and reference['asset_id'] in catalog.assets
            and catalog.assets[reference['asset_id']]['path'] == relative
            and reference['pointer'] == pointer,
            'Catalog reference detached from the original source value: ' + relative)


def _coverage_counts(coverage, plan, actors):
    """Summarize the checked contributor sets; do not reclassify surfaces."""
    unresolved = set(coverage['boundary_unresolved_sample_ids'])
    rows = []
    for actor in actors:
        samples = [sid for sid, address in plan['samples'].items()
                   if address['owner_id'] == actor]
        exposed = [sid for sid in samples if coverage['sample_witnesses'][sid]]
        rows.append({
            'actor_id': actor,
            'material_sample_count': len(samples),
            'exposed_sample_count': len(exposed),
            'unsupported_sample_count': len(samples) - len(exposed),
            'boundary_unresolved_sample_count': sum(sid in unresolved for sid in samples),
            'contributing_observation_ids': sorted({oid for sid in samples
                                                    for oid in coverage['sample_witnesses'][sid]}),
        })
    return rows


def audit_catalog(root, case, source, captures, summary, surface_plan, modules):
    """Return the unchanged reader objects plus a bounded current-view proof.

Native extraction and independent-process ray readback are prerequisites owned
by the measurement stage. This audit binds their saved records to the actual
PNG inputs and simulator targets, then checks all 32 selections at each of six
sampled world states. It does not promote a source to a training split.
"""
    require(summary.get('schema') == 'dancemotion.step68.native_measurement.v1'
            and summary.get('status') == 'NEW_MOTION_NATIVE_EVIDENCE_WRITTEN'
            and summary.get('case') == case['name'],
            'Catalog needs the completed measurement receipt for this scene')
    adapter = modules['dm65_catalog']
    identity = adapter.identity_rows(source, captures, modules)
    paths = {'source': case['source'], 'plan': case['work'] + '/surface_plan.json',
             'measurements': case['work'] + '/measurements.json'}
    catalog, store, supervisor = adapter.build_catalog(
        root, source, captures, modules, summary, paths)
    catalog.validate()
    store.recheck_all()
    before = _hash({'observations': catalog.observations,
                    'supervision': catalog.supervision, 'assets': catalog.assets})

    frames, cameras, actors = (case[key] for key in ('source_frames', 'camera_order', 'actor_ids'))
    require(len(frames) == 6 and frames == sorted(set(frames)), 'Expected six original source samples')
    require(cameras == [*modules['capture_core'].CAMERAS, 'camera_sweep_001'],
            'Step67 fixed and sampled camera inventory changed')
    require(actors == ['dancer_001'], 'Expected the original singleton recording instance')
    require(identity['camera_ids'] == sorted(cameras)
            and [frame['truth']['source_frame'] for frame in identity['frames']] == frames,
            'Catalog identity inventory differs from the retained capture')
    require(len(catalog.by_id) == 30 and len(catalog.stream_ids) == 5,
            'Expected the 30 actual images in five persistent streams')
    require(_same(supervisor.plan, surface_plan), 'Passed material plan differs from saved evidence')
    require(len(surface_plan['samples']) == 414
            and Counter(address['owner_id'] for address in surface_plan['samples'].values())
            == Counter({'dancer_001': 414}), 'Material plan lost an original body sample')

    truth = catalog.supervision
    require(set(truth['episodes']) == {identity['episode_id']}
            and set(truth['sessions']) == {identity['session_id']},
            'A case may contain only its original scene and appearance session')
    episode = truth['episodes'][identity['episode_id']]
    tokens = episode['lineage_tokens']
    require(tokens == identity['lineage_tokens'] == case['lineage_tokens']
            and tokens == sorted(set(tokens))
            and len([token for token in tokens if token.startswith('experiment:')]) == 2
            and len([token for token in tokens if token.startswith('recording:')]) == 1,
            'Child recording and accepted parent experiment ancestry changed')
    require(episode['split_assignment'] == 'unassigned', 'A capture cannot invent a training split')
    _asset_reference(catalog, episode['source_scene_ref'], case['source'], '')
    require(catalog.inputs(store, []) == (), 'Empty selection invented an image')

    worlds = truth['world_samples']
    require(len(worlds) == 6
            and set(worlds) == {frame['world_id'] for frame in identity['frames']},
            'World inventory differs from the six recorded states')
    result_frames, stream_by_camera = [], {}
    material_ids = set(surface_plan['samples'])
    states = modules['dm59_measure'].STATES
    total_exposure = Counter()

    for frame in identity['frames']:
        wid, original_truth = frame['world_id'], frame['truth']
        world = worlds[wid]
        f, timestamp = original_truth['source_frame'], original_truth['time_seconds']
        require(world['source_frame'] == f and _same(world['timestamp_s'], timestamp),
                'Catalog changed the exact recorded time')
        _asset_reference(catalog, world['source_state_ref'], case['source'],
                         '/frames/' + str(original_truth['source_sample_index']))
        complete = store.resolve(world['joint_truth_ref'])
        require(_same(complete, original_truth['people'])
                and [person['id'] for person in complete] == actors
                and all(len(person['joints_world_m']) == 32 for person in complete),
                'The complete 32-joint target differs from the original annotation')
        original = store.resolve(world['source_state_ref'])
        require(original['frame'] == f and _same(original['time_seconds'], timestamp)
                and _same([person['canonical_state'] for person in complete], original['people']),
                'World target detached from the original recording sample')
        target_hash = _hash(complete)
        by_camera = {view['camera_id']: view for view in frame['views']}
        require(len(by_camera) == len(frame['views']) == 5 and set(by_camera) == set(cameras),
                'Missing or duplicated original camera observation')
        records, view_proofs = {}, []

        for camera in cameras:
            view = by_camera[camera]
            oid = view['observation_id']
            supervised = catalog.supervised(oid)
            v = supervised['view']
            require(supervised['world_sample'] == world
                    and v['source_camera_id'] == camera
                    and supervised['binding']['view_id'] == view['id'],
                    'Observation bound to another world or camera')
            target = supervisor.target(oid)
            require(target['origin'] == 'simulator_truth_not_prediction'
                    and _same(target['complete_pose'], complete),
                    'Reading a view altered its complete simulator target')
            record = target['view_evidence']
            records[oid] = record
            require(record['observation_id'] == oid and record['camera_id'] == camera,
                    'Cross-camera evidence substituted')
            require(_same(store.resolve(v['surface_probe_plan_ref']), surface_plan),
                    'Observation uses a different material plan')
            _asset_reference(catalog, v['surface_probe_plan_ref'], paths['plan'], '')
            cref, pref = v['camera_sample_ref'], v['projected_labels_ref']
            _asset_reference(catalog, cref, view['annotation_path'], view['camera_pointer'])
            _asset_reference(catalog, pref, view['annotation_path'],
                             '/images/' + str(view['image_index']) + '/people')
            require(cref['asset_id'] == pref['asset_id'], 'Calibration and projection use different captures')
            camera_value = target['camera_supervision']
            require(_same(camera_value, view['camera']), 'Camera differs from the actual native time sample')
            image = view['image']
            require(camera_value['native_signature'] == image['native_witness']['camera_signature'],
                    'Camera calibration detached from the original render witness')
            require(_same(store.resolve(pref), image['people']), 'Original projections changed')
            inputs = catalog.inputs(store, [oid])
            require(len(inputs) == 1 and type(inputs[0]) is modules['dm55_catalog'].SensorInput,
                    'The shared reader did not return its original sensor input type')
            inp = inputs[0]
            require({field.name for field in fields(inp)} == SENSOR_FIELDS,
                    'A privileged field entered the sensor input')
            row = catalog.by_id[oid]
            png_hash = digest(inp.png_bytes)
            require(inp.observation_token == oid and inp.stream_token == row['stream_id']
                    and _same(inp.timestamp_s, timestamp)
                    and (inp.width, inp.height) == (row['width'], row['height'])
                    and png_hash == image['file']['sha256']
                    == catalog.assets[row['image_asset_id']]['sha256']
                    and catalog.assets[row['image_asset_id']]['path'] == image['path'],
                    'Sensor payload differs from the actual captured image')
            require(camera not in stream_by_camera or stream_by_camera[camera] == row['stream_id'],
                    'Camera stream identity changes across the saved samples')
            stream_by_camera[camera] = row['stream_id']
            counts = Counter(value['state'] for value in record['surface_samples'].values())
            require(set(record['surface_samples']) == material_ids and set(counts) <= set(states),
                    'Missing or unknown original material-point measurement')
            total_exposure.update(counts)
            view_proofs.append({
                'camera_id': camera, 'observation_id': oid, 'stream_id': row['stream_id'],
                'png_path': image['path'], 'png_sha256': png_hash,
                'width': inp.width, 'height': inp.height,
                'camera_sample_ref': copy.deepcopy(cref), 'camera_sha256': _hash(camera_value),
                'complete_pose_sha256': target_hash, 'view_evidence_sha256': _hash(record),
                'surface_state_counts': {state: counts[state] for state in states},
            })

        subsets = []
        for size in range(len(cameras) + 1):
            for selected in combinations(cameras, size):
                ids = [by_camera[camera]['observation_id'] for camera in selected]
                coverage = supervisor.coverage(ids, world_sample_id=wid)
                expected = {sid: sorted(oid for oid in ids
                                       if records[oid]['surface_samples'][sid]['state'] == 'exposed_sample')
                            for sid in surface_plan['samples']}
                require(coverage['sample_witnesses'] == expected,
                        'Current-view material contributors differ from measured evidence')
                unsupported = sorted(sid for sid, contributors in expected.items() if not contributors)
                unresolved = sorted(sid for sid in unsupported if any(
                    records[oid]['surface_samples'][sid]['state'] == 'boundary_unresolved' for oid in ids))
                require(sorted(coverage['unsupported_sample_ids']) == unsupported
                        and sorted(coverage['boundary_unresolved_sample_ids']) == unresolved,
                        'Unsupported or unresolved material membership changed')
                require(coverage['world_sample_id'] == wid
                        and coverage['complete_pose_target_ref'] == world['joint_truth_ref']
                        and coverage['complete_target_retained'] is True
                        and coverage['learned_fusion'] is False
                        and coverage['joint_positions_become_observed'] is False,
                        'Coverage altered the complete target or claimed observed joints')
                if ids:
                    require(catalog.group_target(catalog.group(ids)) == world,
                            'Selecting current views changed the world target')
                require(_same(supervisor.coverage(list(reversed(ids)), world_sample_id=wid), coverage),
                        'Current coverage depends on input order')
                per_actor = _coverage_counts(coverage, surface_plan, actors)
                subsets.append({
                    'selected_camera_ids': list(selected), 'observation_ids': ids,
                    'coverage_sha256': _hash(coverage), 'complete_pose_sha256': target_hash,
                    'material_sample_count': len(material_ids),
                    'exposed_sample_count': len(material_ids) - len(unsupported),
                    'unsupported_sample_count': len(unsupported),
                    'boundary_unresolved_sample_count': len(unresolved),
                    'contributing_observation_ids': sorted({oid for values in expected.values() for oid in values}),
                    'per_actor': per_actor,
                })
        require(len(subsets) == 32, 'Incomplete current camera-selection inventory')
        result_frames.append({
            'source_frame': f, 'timestamp_s': timestamp, 'world_sample_id': wid,
            'complete_actor_ids': list(actors), 'joint_target_count': 32,
            'complete_pose_sha256': target_hash, 'views': view_proofs, 'subsets': subsets,
        })

    store.recheck_all()
    require(before == _hash({'observations': catalog.observations,
                             'supervision': catalog.supervision, 'assets': catalog.assets}),
            'Reading evidence mutated the catalog')
    require(sum(total_exposure.values()) == 12420, 'Material query inventory differs')
    proof = {
        'schema': SCHEMA, 'status': STATUS, 'case': case['name'],
        'episode_id': identity['episode_id'], 'session_id': identity['session_id'],
        'frame_count': 6, 'world_sample_count': 6, 'observation_count': 30,
        'stream_count': 5, 'actor_count': 1, 'joint_targets_per_world': 32,
        'unique_timestamped_joint_targets': 192, 'joint_queries': 960,
        'material_sample_count': 414, 'material_queries': 12420, 'subset_count': 192,
        'surface_state_counts': {state: total_exposure[state] for state in states},
        'material_plan_sha256': _hash(surface_plan),
        'sensor_input_fields': sorted(SENSOR_FIELDS), 'calibration_in_model_inputs': False,
        'complete_targets_preserved': True, 'current_views_only': True,
        'catalog_metadata_unchanged': True, 'lineage_tokens': list(tokens),
        'split_assignment': 'unassigned', 'frames': result_frames,
        'limits': [
            'Material-point exposure is a sparse geometric measurement, not visible body area or joint visibility.',
            'Six original source samples do not establish visibility between those samples or temporal tracking.',
            'Complete poses, camera calibration and source identities remain simulator supervision.',
            'This scene and the other Step67 motion remain related through their Step66 and Step50 reports.',
            'No learned inference, new image, source retiming, training split or training approval is created.',
        ],
    }
    return catalog, store, supervisor, proof
