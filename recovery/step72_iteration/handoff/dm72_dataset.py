"""Assemble verified five-view RGB/geometry records for the Step72 comparison.

The complete dataset is published only after all eight unchanged capture
verifiers reproduce. Historical RGB and labels stay byte/value exact. New IDs
identify the actual new source, camera, timestamp and render bindings; they do
not claim old catalog identities or an independent source-family split.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

import dm72_capture as capture
from dm72_io import ordinary, publish, read, require, sha
from dm72_selection import encoded as selection_encoded


SCHEMA = 'dancemotion.step72.dataset.v1'
CAMERAS = (*capture.FIXED, capture.MOVING)
SHARED_ANCESTOR = 'experiment:70eb372f6cd85dd814775eee3bdd7b6f92827b76006a122414aeb5c38c155bd9'
ANCHOR_PIXEL_TOLERANCE = .02


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def identifier(prefix, value):
    return prefix + digest(encoded(value))


def _matrix(value, shape, label):
    a = np.asarray(value, dtype=np.float64)
    require(a.shape == shape and np.isfinite(a).all(), 'Incomplete/nonfinite ' + label)
    return a


def _people(frame, image, names):
    require(len(frame['people']) == len(image['people']) == 1, 'Expected one fully labeled person')
    person, projected = frame['people'][0], image['people'][0]
    require(person['id'] == projected['id'] == 'dancer_001', 'Canonical singleton identity changed')
    require(set(person['joints_world_m']) == set(projected['joints']) == set(names), 'Complete joint set required')
    xy = [projected['joints'][joint]['pixel_xy'] for joint in names]
    xyz = [person['joints_world_m'][joint] for joint in names]
    native = [image['native_witness']['projected_joint_pixels']['dancer_001'][joint] for joint in names]
    _matrix(xy, (32, 2), 'projected targets')
    _matrix(xyz, (32, 3), 'world targets')
    _matrix(native, (32, 2), 'native projection witness')
    require(all(projected['joints'][joint]['in_image'] and projected['joints'][joint]['within_clip'] for joint in names),
            'A required fully framed joint left the camera domain')
    return xy, xyz, native


def _new_case_rows(root, case, selection, names, edges, documents, proofs, clip, tokens):
    chosen = selection['cases'][case]
    source_relative = 'project/data/physics_step72_' + case + '.json'
    source_sha = sha(ordinary(root, source_relative))
    require(SHARED_ANCESTOR in tokens and chosen['source_family_split_assignment'] == 'unassigned',
            'Source-family ancestry or assignment changed')
    instance = clip['motion']['instances'][0]
    recording = clip['motion']['recordings'][instance['recording_id']]
    require(recording['canonical_sha256'] == chosen['canonical_sha256'], 'Selected recording changed')
    require(instance['translation_xy_m'] == [0., 0.], 'Common scene placement changed')
    observations = {}
    for partition in capture.PARTITIONS:
        doc = documents[partition]
        proof = proofs[partition]
        require(doc['joint_names'] == names and doc['skeleton_edges'] == edges, 'Native joint contract changed')
        require(doc['source_manifest'] == source_relative.removeprefix('project/')
                and doc['input_sha256'][doc['source_manifest']] == source_sha,
                'Capture is detached from its actual scene descriptor')
        require(doc['selected_source_frames'] == chosen['source_frames'], 'Capture selection changed')
        by_frame = {frame['source_frame']: frame for frame in doc['frames']}
        require(len(by_frame) == len(chosen['source_frames']), 'Duplicate/missing frame truth')
        for image in doc['images']:
            frame = by_frame[image['source_frame']]
            require(frame['time_seconds'] == image['time_seconds'], 'Image/world timestamps disagree')
            xy, xyz, native = _people(frame, image, names)
            key = (image['source_frame'], image['camera_id'])
            require(key not in observations, 'Duplicate new observation')
            observations[key] = (frame, image, xy, xyz, native, proof)
    rows, witnesses = [], {}
    for source_frame in chosen['source_frames']:
        world_binding = {
            'schema': 'dancemotion.step72.world_binding.v1', 'case_id': case,
            'source_manifest': source_relative, 'source_sha256': source_sha,
            'recording_id': instance['recording_id'], 'recording_descriptor': recording,
            'source_frame': source_frame,
            'source_time_s': clip['frames'][source_frame - 1]['time_seconds'],
            'instance': instance,
        }
        world_id = identifier('step72_world_', world_binding)
        first_xyz = None
        for camera_id in CAMERAS:
            frame, image, xy, xyz, native, proof = observations[(source_frame, camera_id)]
            if first_xyz is None:
                first_xyz = _matrix(xyz, (32, 3), 'world targets')
            require(float(np.max(np.abs(_matrix(xyz, (32, 3), 'world targets') - first_xyz))) <= 1e-10,
                    'Fixed/moving views disagree about one source state')
            image_path = 'project/' + image['path']
            image_sha = image['file']['sha256']
            require(sha(ordinary(root, image_path)) == image_sha, 'New image bytes changed')
            observation_binding = {
                'schema': 'dancemotion.step72.observation_binding.v1', 'world_state_id': world_id,
                'camera_id': camera_id, 'annotations_path': proof['annotations_path'],
                'annotations_sha256': proof['annotations_sha256'], 'image_path': image_path,
                'image_sha256': image_sha,
                'camera_signature': image['native_witness']['camera_signature'],
            }
            sample_id = identifier('step72_obs_', observation_binding)
            row = {
                'sample_id': sample_id, 'case_id': case, 'camera_id': camera_id,
                'source_frame': source_frame, 'source_time_s': frame['time_seconds'],
                'world_state_id': world_id, 'image_path': image_path, 'image_sha256': image_sha,
                'pixel_xy': xy, 'joint_world_xyz': xyz,
                'role': 'training' if chosen['role'] == 'train' else 'reserved',
                'narrow_fit': chosen['role'] == 'train' and source_frame in chosen['narrow_source_frames'],
                'nearest_training_pose_rms_m': None,
                'lineage_tokens': list(tokens), 'source_recording_id': instance['recording_id'],
                'source_family_split_assignment': 'unassigned',
                'source_binding': world_binding, 'observation_binding': observation_binding,
            }
            rows.append(row)
            witnesses[sample_id] = native
    require(len(observations) == len(rows), 'Undeclared observation remains')
    return rows, witnesses


def _historical_rows(root, names, edges):
    base = 'reference/input/'
    sensors = read(root, base + 'sensors.json')
    targets = read(root, base + 'targets.json')
    provenance = read(root, base + 'provenance.json')
    require(targets['joint_names'] == names and targets['skeleton_edges'] == edges,
            'Historical joint contract changed')
    require(len(sensors) == len(targets['rows']) == 20, 'Expected the original twenty historical records')
    require(len({sensor['sample_id'] for sensor in sensors}) == 20, 'Historical sample identity repeated')
    annotations = {}
    bindings = {base + name: sha(ordinary(root, base + name))
                for name in ('sensors.json', 'targets.json', 'provenance.json', 'experiment.json')}
    for original, descriptor in provenance['original_annotations'].items():
        path = base + descriptor['path']
        require(sha(ordinary(root, path)) == descriptor['sha256'], 'Historical source annotation changed')
        annotations[original] = read(root, path)
        bindings[path] = descriptor['sha256']
    rows, witnesses = [], {}
    for sensor, target in zip(sensors, targets['rows']):
        require(sensor['sample_id'] == target['sample_id'], 'Historical sensor/target association changed')
        require((sensor['width'], sensor['height']) == (1280, 720), 'Historical dimensions changed')
        document = annotations[target['annotation_path']]
        image = document['images'][target['image_index']]
        require(image['source_frame'] == target['source_frame'] and image['camera_id'] == target['camera_id']
                and image['path'] == target['original_image_path']
                and image['time_seconds'] == target['timestamp_s'], 'Historical source reference changed')
        frames = [frame for frame in document['frames'] if frame['source_frame'] == target['source_frame']]
        require(len(frames) == 1, 'Historical source frame missing')
        xy, xyz, native = _people(frames[0], image, names)
        require(xy == target['pixel_xy'], 'Historical target values changed')
        image_path = base + sensor['image_path']
        require(sha(ordinary(root, image_path)) == sensor['png_sha256'] == image['file']['sha256'],
                'Historical original PNG bytes changed')
        require(SHARED_ANCESTOR in target['lineage_tokens'], 'Historical source ancestor was lost')
        row = {
            'sample_id': target['sample_id'], 'case_id': target['case'], 'camera_id': target['camera_id'],
            'source_frame': target['source_frame'], 'source_time_s': target['timestamp_s'],
            'world_state_id': target['world_sample_id'], 'image_path': image_path,
            'image_sha256': sensor['png_sha256'], 'pixel_xy': target['pixel_xy'], 'joint_world_xyz': xyz,
            'role': 'historical', 'narrow_fit': False, 'nearest_training_pose_rms_m': None,
            'episode_id': target['episode_id'], 'lineage_tokens': target['lineage_tokens'],
            'source_family_split_assignment': 'unassigned',
            'historical_source': {'sample_id': target['sample_id'], 'world_sample_id': target['world_sample_id'],
                                  'annotation_path': target['annotation_path'], 'image_index': target['image_index'],
                                  'original_image_path': target['original_image_path']},
        }
        rows.append(row)
        witnesses[row['sample_id']] = native
    return rows, witnesses, bindings


def _novelty(rows, names, selection_audit):
    pelvis = names.index('pelvis')
    worlds = {}
    for row in rows:
        worlds.setdefault((row['role'], row['world_state_id']), row)
    training = [row for (role, _), row in worlds.items() if role == 'training']
    require(len(training) == 64, 'Reserved distances require exactly the 64 selected training states')
    points = np.asarray([row['joint_world_xyz'] for row in training], dtype=np.float64)
    points -= points[:, pelvis:pelvis + 1, :]
    audit_lookup = {
        (case, entry['source_frame']): entry
        for case, content in selection_audit['cases'].items() for entry in content['selected_rows']
    }
    distances, max_discrepancy = {}, 0.
    for (role, world_id), row in worlds.items():
        if role != 'reserved':
            continue
        xyz = np.asarray(row['joint_world_xyz'], dtype=np.float64)
        centered = xyz - xyz[pelvis]
        value = float(np.sqrt(np.mean(np.sum((points - centered[None]) ** 2, axis=2), axis=1)).min())
        expected = audit_lookup[(row['case_id'], row['source_frame'])]
        difference = abs(value - expected['nearest_broad_training_pose_rms_m'])
        require(difference <= 1e-9, 'Native reserved pose distance disagrees with frozen geometry selection')
        max_discrepancy = max(max_discrepancy, difference)
        distances[world_id] = (value, expected)
    for row in rows:
        if row['role'] == 'reserved':
            value, expected = distances[row['world_state_id']]
            row['nearest_training_pose_rms_m'] = value
            for field in ('near_neutral_5mm', 'pose_rms_distance_to_initial_m',
                          'exact_state_in_complete_training_recordings', 'exact_state_in_selected_training_records'):
                row[field] = expected[field]
    return {'reserved_states': len(distances), 'selected_training_states': len(training),
            'pelvis_relative': True, 'maximum_difference_from_frozen_selection_m': max_discrepancy,
            'independent_learner_side_recheck_required': True}


def _decode(root, row):
    path = ordinary(root, row['image_path'])
    require(sha(path) == row['image_sha256'], 'PNG changed before decoding')
    with Image.open(path) as image:
        require(image.format == 'PNG' and image.mode == 'RGB' and image.size == (1280, 720),
                'Expected original 1280 by 720 RGB8 PNG')
        image.load()
        pixels = np.array(image, dtype=np.uint8, copy=True)
    require(pixels.shape == (720, 1280, 3) and sha(path) == row['image_sha256'], 'Image changed during decoding')
    return pixels


def _duplicates(root, rows):
    png_groups, rgb_groups = defaultdict(list), defaultdict(list)
    by_id = {row['sample_id']: row for row in rows}
    for index, row in enumerate(rows):
        pixels = _decode(root, row)
        decoded_sha = digest(pixels.tobytes(order='C'))
        row['decoded_rgb_sha256'] = decoded_sha
        png_groups[row['image_sha256']].append(row['sample_id'])
        rgb_groups[decoded_sha].append(row['sample_id'])
        if (index + 1) % 50 == 0:
            print('STEP72_DATASET_RGB_AUDIT ' + str(index + 1) + '/' + str(len(rows)), flush=True)
    groups = []
    for value, ids in sorted(rgb_groups.items()):
        if len(ids) < 2:
            continue
        largest = 0.
        for a, b in itertools.combinations(ids, 2):
            delta = np.asarray(by_id[a]['pixel_xy']) - np.asarray(by_id[b]['pixel_xy'])
            largest = max(largest, float(np.linalg.norm(delta, axis=1).max()))
        roles = sorted({by_id[i]['role'] for i in ids})
        groups.append({'decoded_rgb_sha256': value, 'sample_ids': ids, 'roles': roles,
                       'cross_role': len(roles) > 1, 'maximum_target_disagreement_px': largest})
    return {
        'records': len(rows), 'unique_png_file_hashes': len(png_groups), 'unique_decoded_rgb_hashes': len(rgb_groups),
        'decoded_rgb_hash_definition': 'SHA256 of Pillow RGB8 decoded row-major pixel bytes; all images 1280 by 720',
        'decoded_rgb_duplicate_groups': groups,
        'png_byte_duplicate_groups': [{'sha256': value, 'sample_ids': ids}
                                      for value, ids in sorted(png_groups.items()) if len(ids) > 1],
        'cohorts': {role: {'records': len(members),
                           'unique_decoded_rgb_hashes': len({row['decoded_rgb_sha256'] for row in members})}
                    for role in ('training', 'reserved', 'historical')
                    for members in [[row for row in rows if row['role'] == role]]},
    }


def _pose_groups(rows, names):
    worlds = {}
    for row in rows:
        worlds.setdefault((row['role'], row['world_state_id']), row)
    world_groups, centered_groups = defaultdict(list), defaultdict(list)
    pelvis = names.index('pelvis')
    for (role, world_id), row in worlds.items():
        xyz = np.asarray(row['joint_world_xyz'], dtype=np.float64)
        center = xyz - xyz[pelvis]
        descriptor = {'role': role, 'world_state_id': world_id, 'case_id': row['case_id'], 'source_frame': row['source_frame']}
        world_groups[digest(encoded(row['joint_world_xyz']))].append(descriptor)
        centered_groups[digest(encoded(center.tolist()))].append(descriptor)
    def items(groups):
        return [{'joint_pose_sha256': value, 'world_states': members,
                 'pairs': [[a['world_state_id'], b['world_state_id']] for a, b in itertools.combinations(members, 2)]}
                for value, members in sorted(groups.items()) if len(members) > 1]
    return {'world_states': len(worlds), 'exact_world_joint_pose_groups': items(world_groups),
            'exact_root_relative_joint_pose_groups': items(centered_groups),
            'scope': 'Exact sampled 32-joint coordinate equality; no tolerance-based diversity or identity claim'}


def _anchor_comparisons(root, rows, witnesses):
    fresh = {(row['case_id'], row['source_frame'], row['camera_id']): row for row in rows if row['narrow_fit']}
    historical = [row for row in rows if row['role'] == 'historical']
    require(len(fresh) == len(historical) == 20, 'Original four-state anchor comparison is incomplete')
    comparisons = []
    for old in historical:
        new = fresh[(old['case_id'], old['source_frame'], old['camera_id'])]
        target_error = np.linalg.norm(np.asarray(new['pixel_xy']) - np.asarray(old['pixel_xy']), axis=1)
        native_error = np.linalg.norm(np.asarray(witnesses[new['sample_id']]) - np.asarray(witnesses[old['sample_id']]), axis=1)
        world_error = np.linalg.norm(np.asarray(new['joint_world_xyz']) - np.asarray(old['joint_world_xyz']), axis=1)
        require(float(target_error.max()) <= ANCHOR_PIXEL_TOLERANCE
                and float(native_error.max()) <= ANCHOR_PIXEL_TOLERANCE
                and float(world_error.max()) <= 1e-10,
                'Fresh anchor geometry differs from the original source/camera fixture')
        pixels_new, pixels_old = _decode(root, new), _decode(root, old)
        difference = np.abs(pixels_new.astype(np.int16) - pixels_old.astype(np.int16))
        comparisons.append({
            'case_id': old['case_id'], 'source_frame': old['source_frame'], 'camera_id': old['camera_id'],
            'fresh_sample_id': new['sample_id'], 'historical_sample_id': old['sample_id'],
            'maximum_target_projection_difference_px': float(target_error.max()),
            'maximum_native_projection_difference_px': float(native_error.max()),
            'maximum_world_joint_difference_m': float(world_error.max()),
            'png_bytes_equal': new['image_sha256'] == old['image_sha256'],
            'decoded_rgb_equal': bool(np.array_equal(pixels_new, pixels_old)),
            'rgb_absolute_difference_mean_0_255': float(difference.mean()),
            'rgb_absolute_difference_max_0_255': int(difference.max()),
            'rgb_difference_rms_0_255': float(np.sqrt(np.mean(difference.astype(np.float64) ** 2))),
            'changed_pixel_fraction': float(np.any(difference != 0, axis=2).mean()),
        })
    return {'pairs': comparisons, 'projection_tolerance_px': ANCHOR_PIXEL_TOLERANCE,
            'world_joint_tolerance_m': 1e-10,
            'rgb_differences_are_measured_not_a_gate': True,
            'comparison_scope': 'Fresh narrow and broad branches share the same current render cohort; original20 are historical audit only'}


def _target_bounds(rows, witnesses):
    summaries = {}
    for role in ('training', 'reserved', 'historical'):
        for camera in CAMERAS:
            members = [row for row in rows if row['role'] == role and row['camera_id'] == camera]
            projected = np.asarray([row['pixel_xy'] for row in members], dtype=np.float64)
            native = np.asarray([witnesses[row['sample_id']] for row in members], dtype=np.float64)
            error = np.linalg.norm(projected - native, axis=2)
            require(float(error.max()) <= .002, 'A target differs from its native projection witness')
            summaries[role + '/' + camera] = {
                'images': len(members), 'joint_projections': len(members) * 32,
                'target_xy_min_px': projected.min(axis=(0, 1)).tolist(),
                'target_xy_max_px': projected.max(axis=(0, 1)).tolist(),
                'native_witness_xy_min_px': native.min(axis=(0, 1)).tolist(),
                'native_witness_xy_max_px': native.max(axis=(0, 1)).tolist(),
                'maximum_target_to_native_projection_error_px': float(error.max()),
            }
    return summaries


def build_dataset(root):
    """Validate all 480 fresh and 20 historical observations, then publish once."""
    root = Path(root).resolve()
    require(not (root / 'dataset.json').exists() and not (root / 'results/dataset_audit.json').exists(),
            'Dataset/audit already exists; preserve this run')
    selection = read(root, 'selection.json')
    selection_audit = read(root, 'evidence/coverage_selection.json')
    require(selection_audit['selection_sha256'] == digest(selection_encoded(selection)),
            'Geometry audit is detached from the frozen selection')
    original = read(root, 'reference/input/experiment.json')
    names, edges = original['joint_names'], original['skeleton_edges']
    require(len(names) == len(set(names)) == 32 and names[0] == 'pelvis'
            and original['camera_order'] == list(CAMERAS), 'Original observer interface changed')
    input_hashes = {name: sha(ordinary(root, name)) for name in
                   ('selection.json', 'evidence/coverage_selection.json', 'reference/input/experiment.json')}
    rows, witnesses, capture_proofs = [], {}, []
    project = root / 'project'
    modules = capture.bind_modules(project)
    for case in capture.CASES:
        _, clip, _, tokens = capture._native_case(root, case, modules)
        documents, proofs = {}, {}
        for partition in capture.PARTITIONS:
            document, _, proof = capture.load_capture(root, case, partition)
            documents[partition], proofs[partition] = document, proof
            capture_proofs.append(proof)
            for field in ('annotations', 'report', 'schedule'):
                input_hashes[proof[field + '_path']] = proof[field + '_sha256']
            for field in ('native_receipt', 'render_process_receipt', 'verification_process_receipt',
                          'render_log', 'verification_log', 'preview'):
                input_hashes[proof[field + '_path']] = proof[field + '_sha256']
            if 'camera_request_path' in proof:
                input_hashes[proof['camera_request_path']] = proof['camera_request_sha256']
        new_rows, new_witnesses = _new_case_rows(root, case, selection, names, edges, documents, proofs, clip, tokens)
        rows.extend(new_rows)
        witnesses.update(new_witnesses)
    historical, old_witnesses, historical_hashes = _historical_rows(root, names, edges)
    rows.extend(historical)
    witnesses.update(old_witnesses)
    input_hashes.update(historical_hashes)
    require(len(capture_proofs) == 8 and len(rows) == 500
            and Counter(row['role'] for row in rows) == {'training': 320, 'reserved': 160, 'historical': 20},
            'Full capture/dataset cohort count differs')
    require(len({row['sample_id'] for row in rows}) == len({row['image_path'] for row in rows}) == 500,
            'Sample identities or file paths repeat')
    require(sum(row['narrow_fit'] for row in rows) == 20, 'Narrow cohort lost an original fitted world state')
    require([row['role'] for row in rows] == ['training'] * 320 + ['reserved'] * 160 + ['historical'] * 20,
            'Dataset row order changed')
    novelty = _novelty(rows, names, selection_audit)
    duplicates = _duplicates(root, rows)
    poses = _pose_groups(rows, names)
    anchors = _anchor_comparisons(root, rows, witnesses)
    bounds = _target_bounds(rows, witnesses)
    dataset = {
        'schema': SCHEMA, 'width': 1280, 'height': 720, 'input_width': 640, 'input_height': 360,
        'joint_names': names, 'skeleton_edges': edges, 'camera_order': list(CAMERAS),
        'rows': rows, 'source_family_count': 1, 'split_assignment': 'unassigned',
        'independent_generalization_test': False, 'source_training_approval_changed': False,
        'selection_file': 'selection.json', 'selection_sha256': input_hashes['selection.json'],
        'source_family_shared_ancestor': SHARED_ANCESTOR,
        'input_sha256': input_hashes,
        'model_inputs': 'RGB only; metadata, camera geometry, world truth, lineage and role are supervision/evaluation only',
        'role_scope': 'Reserved whole performances within the same fixed-stance source family; not an independent-family test',
        'fresh_render_scope': 'All 480 fresh records use the same current Blender 5.0.1 capture settings; the original 20 remain historical audit',
        'visibility': 'Geometric joint centers only; no claim of measured anatomical joint visibility',
    }
    audit = {
        'schema': 'dancemotion.step72.dataset_audit.v1', 'status': 'STEP72_DATASET_VERIFIED',
        'counts': {'training': 320, 'reserved': 160, 'historical': 20, 'narrow': 20},
        'capture_proofs': capture_proofs, 'input_sha256': input_hashes,
        'dataset_value_sha256': digest(encoded(dataset)),
        'dataset_value_encoding': 'UTF8 json.dumps(sort_keys=True,separators=(comma,colon),allow_nan=False)',
        'reserved_pose_distance_audit': novelty, 'image_duplicates': duplicates,
        'joint_pose_duplicates': poses, 'fresh_historical_anchor_comparison': anchors,
        'target_bounds_from_native_witnesses': bounds,
        'source_family_count': 1, 'split_assignment': 'unassigned',
        'original_source_approvals_and_catalogs_unchanged': True,
        'learner_executed': False,
    }
    for name, expected in input_hashes.items():
        require(sha(ordinary(root, name)) == expected, 'Dataset proof changed during assembly: ' + name)
    for row in rows:
        require(sha(ordinary(root, row['image_path'])) == row['image_sha256'], 'Image changed during dataset assembly')
    (root / 'results').mkdir(parents=True, exist_ok=True)
    publish(root / 'results/dataset_audit.json', audit)
    # Presence of dataset.json is the final commit marker for a complete dataset.
    publish(root / 'dataset.json', dataset)
    print('STEP72_DATASET_VERIFIED training=320 reserved=160 historical=20', flush=True)
    return dataset
