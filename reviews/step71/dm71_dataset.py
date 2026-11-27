"""Bind the sixty original Step67 observations for frozen CPU evaluation.

The original twenty fit observations are replayed unchanged. The other forty
are unused frames from the same two related episodes, never an independent
test split. This module reads source bytes and labels; it renders no images,
changes no source files, and performs no model inference or optimizer update.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import platform
import stat
import sys
from zipfile import ZipFile

import numpy as np
import PIL
from PIL import Image


DATA_SHA256 = '1fded633117902b28f3338bd40150b8451dfd0cc6ff36de083c9cce144a4ac0c'
STEP67_SHA256 = 'df78b6cfb78274211094a808140007e4072d52732d39f71899df7073dddb8e53'
FRAMES = {'synchronous': (1, 251, 351, 551, 901, 1401),
          'cross_phase': (1, 351, 412, 551, 901, 1401)}


def require(value, message):
    if not value:
        raise ValueError(message)


def sha_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def array_record(value):
    array = np.ascontiguousarray(value)
    require(np.isfinite(array).all(), 'Nonfinite array')
    return {'shape': list(array.shape), 'dtype': str(array.dtype),
            'sha256': sha_bytes(array.tobytes()), 'bytes': int(array.nbytes)}


def reference_module(reference_input):
    source = Path(reference_input).resolve().parent / 'dm69_data.py'
    require(source.is_file() and not source.is_symlink() and sha(source) == DATA_SHA256,
            'The original Step69 RGB/label implementation changed')
    spec = importlib.util.spec_from_file_location('_dm71_unchanged_step69_data', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def grouped_duplicates(rows, key, *, identity='sample_id'):
    groups = {}
    for row in rows:
        groups.setdefault(row[key], []).append(row[identity])
    return [{'sha256': digest, 'members': members} for digest, members in sorted(groups.items())
            if len(members) > 1]


def decode_png(raw, *, width, height):
    # This is exactly the original full-frame Step69 decode/resize operation.
    # Original PNGs must already be RGB; there is no implicit color conversion.
    with Image.open(BytesIO(raw)) as image:
        require(image.format == 'PNG' and image.mode == 'RGB' and image.size == (width, height),
                'Unexpected original PNG format, mode, or dimensions')
        image.verify()
    with Image.open(BytesIO(raw)) as image:
        image.load()
        decoded_hash = sha_bytes(image.tobytes())
        resized = np.asarray(image.resize((640, 360), resample=Image.Resampling.BILINEAR),
                             dtype=np.uint8).copy()
    return resized, decoded_hash


def load_dataset(step67_archive, reference_input):
    """Return images/targets/rows and fit/unused indices; no source writes.

images is uint8 NHWC[60,360,640,3]; targets_xy is float64[60,32,2].
Rows retain the actual Catalog observation/world IDs. original_image_path is
also the exact member name to read from the Step67 archive. Selecting
fit_indices exactly recovers the original twenty-observation ordering.
"""
    archive_path, reference_input = Path(step67_archive).resolve(), Path(reference_input).resolve()
    source = reference_module(reference_input)
    before_reference = source.input_bindings(reference_input)
    reference = source.decode(reference_input)
    exp, ref_provenance = reference['experiment'], reference['provenance']
    require(sha(archive_path) == ref_provenance['step67_return_archive_sha256'] == STEP67_SHA256,
            'The original Step67 return archive binding changed')
    names, edges = exp['joint_names'], exp['skeleton_edges']
    cameras = exp['camera_order']
    require(cameras == ['room_NE', 'room_NW', 'room_SW', 'room_SE', 'camera_sweep_001'],
            'Original camera order changed')
    fit_by_key = {(row['case'], row['source_frame'], row['camera_id']): (i, row)
                  for i, row in enumerate(reference['rows'])}
    episodes = {episode['case']: episode for episode in ref_provenance['episodes']}
    rows, images, worlds = [], [], []
    annotations_bound = {}

    with ZipFile(archive_path) as archive:
        entries = archive.infolist()
        require(len(entries) == len({entry.filename for entry in entries}), 'Duplicate ZIP names')
        for entry in entries:
            name = PurePosixPath(entry.filename)
            require(str(name) == entry.filename and not name.is_absolute()
                    and '\\' not in entry.filename and all(part not in ('', '.', '..') for part in name.parts)
                    and not entry.is_dir() and stat.S_IFMT(entry.external_attr >> 16) in (0, stat.S_IFREG),
                    'Nonordinary source ZIP member')
        manifest = json.loads(archive.read('return_manifest.json'),
                              object_pairs_hook=source._pairs, parse_constant=source._bad_number)
        require(set(manifest['files']) | {'return_manifest.json'} == {entry.filename for entry in entries},
                'Step67 return inventory differs')

        for case, frames in FRAMES.items():
            episode = episodes[case]
            proof_asset = ref_provenance['original_catalog_proofs'][case]
            proof = source.read_json(source.safe(reference_input, proof_asset['path']))
            require(proof['schema'] == 'dancemotion.step68.surface_catalog_proof.v1'
                    and proof['status'] == 'RECORDED_MOTION_SURFACE_CATALOG_VERIFIED'
                    and proof['case'] == case and proof['episode_id'] == episode['episode_id']
                    and proof['lineage_tokens'] == episode['lineage_tokens']
                    and proof['split_assignment'] == 'unassigned', 'Catalog proof identity changed')
            proof_frames = {frame['source_frame']: frame for frame in proof['frames']}
            require(len(proof_frames) == len(proof['frames']) == 6 and set(proof_frames) == set(frames),
                    'Catalog frame inventory differs')
            by_observation, by_world = {}, {}
            for mode, expected_schema, mode_cameras in (
                    ('fixed', 'dancemotion.fixed_camera_geometric_capture.v2', cameras[:4]),
                    ('moving', 'dancemotion.sampled_camera_geometric_capture.v1', cameras[4:])):
                ann_path = 'data/capture_step67_' + case + '_' + mode + '/annotations.json'
                asset = ref_provenance['original_annotations'][ann_path]
                raw = archive.read(ann_path)
                require(sha_bytes(raw) == asset['sha256'] == manifest['files'][ann_path]
                        and raw == source.safe(reference_input, asset['path']).read_bytes(),
                        'Original annotation bytes differ across references')
                annotations_bound[ann_path] = sha_bytes(raw)
                ann = json.loads(raw, object_pairs_hook=source._pairs, parse_constant=source._bad_number)
                require(ann['schema'] == expected_schema and ann['status'] == 'CAPTURE_RENDER_COMPLETE'
                        and ann['selected_source_frames'] == list(frames) and ann['camera_order'] == mode_cameras
                        and ann['joint_names'] == names and ann['skeleton_edges'] == edges,
                        'Explicit Step67 annotation contract changed')
                require(len(ann['images']) == len(frames) * len(mode_cameras), 'Image inventory differs')
                for image_index, image in enumerate(ann['images']):
                    key = (image['source_frame'], image['camera_id'])
                    require(key not in by_observation and key[0] in frames and key[1] in mode_cameras,
                            'Duplicate or unexpected source observation')
                    by_observation[key] = (ann_path, image_index, image)
                require(len(ann['frames']) == len(frames), 'World-frame inventory differs')
                for frame in ann['frames']:
                    require(len(frame['people']) == 1 and frame['people'][0]['id'] == 'dancer_001',
                            'This diagnostic requires exactly the original singleton')
                    xyz = np.asarray([frame['people'][0]['joints_world_m'][joint] for joint in names], dtype=np.float64)
                    require(xyz.shape == (32, 3) and np.isfinite(xyz).all(), 'Invalid complete world joint targets')
                    key = frame['source_frame']
                    if key in by_world:
                        require(np.array_equal(xyz, by_world[key][0]) and frame['time_seconds'] == by_world[key][1],
                                'Fixed and moving views disagree on a world sample')
                    else:
                        by_world[key] = (xyz, frame['time_seconds'])

            for frame in frames:
                pframe = proof_frames[frame]
                xyz, timestamp = by_world[frame]
                require(pframe['timestamp_s'] == timestamp and pframe['complete_actor_ids'] == ['dancer_001']
                        and pframe['joint_target_count'] == 32, 'Catalog world target differs')
                views = {view['camera_id']: view for view in pframe['views']}
                require(len(views) == len(pframe['views']) == 5 and set(views) == set(cameras),
                        'Catalog camera inventory differs')
                worlds.append({'world_sample_id': pframe['world_sample_id'], 'case': case,
                               'source_frame': frame, 'timestamp_s': timestamp,
                               'joint_world_array_sha256': array_record(xyz)['sha256'],
                               'joint_world_array': xyz.tolist(),
                               'max_joint_distance_from_case_initial_m': float(np.linalg.norm(xyz - by_world[1][0], axis=-1).max())})
                for camera in cameras:
                    ann_path, image_index, image = by_observation[(frame, camera)]
                    view = views[camera]
                    require(len(image['people']) == 1 and image['people'][0]['id'] == 'dancer_001',
                            'Unexpected image actor inventory')
                    person, file = image['people'][0], image['file']
                    require(image['path'] == view['png_path'] and image['time_seconds'] == timestamp
                            and (file['width'], file['height']) == (view['width'], view['height']) == (1280, 720),
                            'Image/camera/time association differs from source Catalog')
                    raw = archive.read(image['path'])
                    raw_hash = sha_bytes(raw)
                    require(raw_hash == file['sha256'] == view['png_sha256'] == manifest['files'][image['path']]
                            and len(raw) == file['bytes'], 'Original PNG bytes changed')
                    xy = np.asarray([person['joints'][joint]['pixel_xy'] for joint in names], dtype=np.float64)
                    require(xy.shape == (32, 2) and np.isfinite(xy).all(), 'Invalid complete pixel targets')
                    resized, decoded_hash = decode_png(raw, width=1280, height=720)
                    fit = fit_by_key.get((case, frame, camera))
                    row = {'sample_id': view['observation_id'], 'case': case, 'source_frame': frame,
                           'camera_id': camera, 'actor_id': person['id'], 'annotation_path': ann_path,
                           'image_index': image_index, 'person_index': 0, 'original_image_path': image['path'],
                           'world_sample_id': pframe['world_sample_id'], 'episode_id': episode['episode_id'],
                           'timestamp_s': timestamp, 'lineage_tokens': episode['lineage_tokens'],
                           'pixel_xy': xy.tolist(), 'subset': 'fit' if fit else 'unused',
                           'png_sha256': raw_hash, 'decoded_rgb_sha256': decoded_hash,
                           'resized_rgb_sha256': sha_bytes(resized.tobytes()),
                           'pixel_target_sha256': array_record(xy)['sha256']}
                    if fit:
                        index, expected = fit
                        require(all(row[key] == value for key, value in expected.items()),
                                'Original fit metadata/target mapping changed')
                        sensor = reference['sensors'][index]
                        require(raw == source.safe(reference_input, sensor['image_path']).read_bytes(),
                                'Original fit PNG bytes changed')
                        require(np.array_equal(resized, reference['images'][index]), 'Fit decode changed')
                    rows.append(row)
                    images.append(resized)

    images = np.stack(images)
    targets = np.asarray([row['pixel_xy'] for row in rows], dtype=np.float64)
    fit_indices = [i for i, row in enumerate(rows) if row['subset'] == 'fit']
    unused_indices = [i for i, row in enumerate(rows) if row['subset'] == 'unused']
    require(images.shape == (60, 360, 640, 3) and images.dtype == np.uint8
            and targets.shape == (60, 32, 2) and len(fit_indices) == 20 and len(unused_indices) == 40,
            'Complete sixty-observation inventory changed')
    require(len({row['sample_id'] for row in rows}) == 60 and len({row['world_sample_id'] for row in rows}) == 12,
            'Source observations/world identities were merged')
    require([rows[i]['sample_id'] for i in fit_indices] == [row['sample_id'] for row in reference['rows']]
            and np.array_equal(images[fit_indices], reference['images'])
            and np.array_equal(targets[fit_indices], reference['targets_xy']),
            'Selected fit tensors or order differ from original Step69 decode')
    require(source.input_bindings(reference_input) == before_reference and sha(archive_path) == STEP67_SHA256,
            'Source files changed during input construction')
    duplicate_keys = ('png_sha256', 'decoded_rgb_sha256', 'resized_rgb_sha256', 'pixel_target_sha256')
    overlap = {key: sorted({rows[i][key] for i in fit_indices} & {rows[i][key] for i in unused_indices})
               for key in duplicate_keys}
    provenance = {
        'schema': 'dancemotion.step71.unused_frame_input_provenance.v1',
        'status': 'SIXTY_ORIGINAL_OBSERVATIONS_BOUND',
        'step67_archive': {'path': str(archive_path), 'sha256': STEP67_SHA256, 'bytes': archive_path.stat().st_size},
        'reference_input': str(reference_input), 'reference_input_files_sha256': before_reference,
        'original_data_module_sha256': DATA_SHA256, 'dataset_builder_sha256': sha(Path(__file__)),
        'annotation_sha256': annotations_bound,
        'runtime': {'python': platform.python_version(), 'numpy': np.__version__, 'pillow': PIL.__version__},
        'sample_count': 60, 'fit_count': 20, 'unused_count': 40, 'world_sample_count': 12,
        'unique_joint_world_array_count': len({world['joint_world_array_sha256'] for world in worlds}),
        'source_family_count': 1, 'source_episode_count': 2, 'split_assignment': 'unassigned',
        'source_training_approved': False, 'source_dataset_status_changed': False,
        'independent_generalization_test': False,
        'evaluation_scope': 'Frozen weights on the original twenty fit observations and all forty unused selected Step67 observations from the same related source family.',
        'common_experiment_ancestors': ref_provenance['common_experiment_ancestors'],
        'all_sixty_candidates_retained': True, 'duplicates_silently_excluded': False,
        'source_image_path_is_exact_zip_member': True,
        'resize': exp['resize'], 'label_coordinates': exp['label_coordinates'],
        'normalization': exp['label_normalization'],
        'image_only_model_boundary': exp['model_inputs'],
        'fit_replay_arrays_equal_original_decode_exactly': True,
        'fit_replay_metadata_png_bytes_labels_order_equal_exactly': True,
        'array_bindings': {'rgb_uint8_nhwc': array_record(images), 'native_targets_float64_njc': array_record(targets)},
        'unique_observation_counts': {key: len({row[key] for row in rows}) for key in duplicate_keys},
        'unused_unique_observation_counts': {key: len({rows[i][key] for i in unused_indices}) for key in duplicate_keys},
        'duplicate_groups': {key: grouped_duplicates(rows, key) for key in duplicate_keys},
        'fit_unused_exact_overlaps': overlap,
        'repeated_numeric_joint_world_arrays': grouped_duplicates(worlds, 'joint_world_array_sha256', identity='world_sample_id'),
        'world_records': worlds, 'fit_indices': fit_indices, 'unused_indices': unused_indices,
        'joint_names': names, 'skeleton_edges': edges, 'rows': rows,
        'limitations': [
            'These are twelve recorded case/frame states, including duplicate initial joint arrays; camera views and timestamps are not independent experiments.',
            'Both episodes share the same two experiment ancestors. Unused frames do not constitute an independent source-family split.',
            'Frame1401 returns close to the initial pose; recorded distances are reported without silently removing candidates.',
            'Labels are simulator joint centers. Material exposure, geometric clipping and image bounds are not learned visibility or observed surface landmarks.',
            'No new physics, rendering, dataset promotion, optimizer step or source mutation occurs here.'
        ]}
    return {'images': images, 'targets_xy': targets, 'rows': rows, 'fit_indices': fit_indices,
            'unused_indices': unused_indices, 'joint_names': names, 'skeleton_edges': edges,
            'provenance': provenance}


def check_fit_tensor_equivalence(data, reference_input):
    """Compare the twenty fit tensors with the unchanged original Torch loader."""
    import torch
    root = Path(reference_input).resolve().parent
    sys.path.insert(0, str(root))
    import dm69_train
    require(Path(dm69_train.__file__).resolve() == root / 'dm69_train.py', 'Foreign Step69 numerical loader')
    require(sha(root / 'dm69_train.py') == '53a532b2af3adfa704f77a1c12fd5b98775cea37d41e66755251580133505cf7',
            'Original Torch loader changed')
    _, original_rgb, original_target = dm69_train.load_tensors(Path(reference_input), torch.device('cpu'))
    raw = np.ascontiguousarray(data['images'][data['fit_indices']])
    actual_rgb = torch.from_numpy(raw).permute(0, 3, 1, 2).contiguous().to(dtype=torch.float32)
    actual_rgb.div_(255.0)
    actual_target = torch.from_numpy(np.ascontiguousarray(data['targets_xy'][data['fit_indices']] / 1280.0,
                                                         dtype=np.float32))
    require(torch.equal(original_rgb, actual_rgb) and torch.equal(original_target, actual_target),
            'Normalized fit tensors differ from the original loader')
    return {'status': 'ORIGINAL_TWENTY_FIT_TENSORS_EQUAL_EXACTLY', 'torch_version': str(torch.__version__),
            'model_forwards': 0, 'optimizer_updates': 0,
            'normalized_rgb_float32_nchw': array_record(actual_rgb.numpy()),
            'normalized_targets_float32_njc': array_record(actual_target.numpy())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--step67-archive', required=True, type=Path)
    parser.add_argument('--reference-input', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    data = load_dataset(args.step67_archive, args.reference_input)
    provenance = data['provenance']
    provenance['fit_tensor_equivalence'] = check_fit_tensor_equivalence(data, args.reference_input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(provenance, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'status': provenance['status'], 'fit_count': 20, 'unused_count': 40,
                      'unique_resized_rgb': provenance['unique_observation_counts']['resized_rgb_sha256'],
                      'fit_tensor_status': provenance['fit_tensor_equivalence']['status'],
                      'output': str(args.output.resolve())}))


if __name__ == '__main__':
    main()
