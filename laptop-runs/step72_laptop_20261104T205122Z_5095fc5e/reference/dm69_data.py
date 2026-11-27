"""Portable RGB and supervision boundary for the Step69 diagnostic.

There is no rendering, geometry projection, visibility inference, target crop,
calibration input, or train/test split here. Original annotations remain evidence;
the compact target table is checked against their actual saved values.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path, PurePosixPath


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _pairs(items):
    result = {}
    for key, value in items:
        require(key not in result, 'Duplicate JSON key: ' + key)
        result[key] = value
    return result


def _bad_number(value):
    raise ValueError('Nonfinite JSON number: ' + value)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'),
                      object_pairs_hook=_pairs, parse_constant=_bad_number)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def safe(root, relative):
    require(isinstance(relative, str) and '\\' not in relative, 'Invalid relative path')
    path = PurePosixPath(relative)
    require(relative and not path.is_absolute() and str(path) == relative
            and all(x not in ('', '.', '..') for x in path.parts), 'Unsafe path: ' + relative)
    root = Path(root).resolve()
    current = root
    for part in path.parts:
        current = current / part
        require(not current.is_symlink(), 'Symlink input: ' + relative)
    require(current.is_file(), 'Missing ordinary input: ' + relative)
    require(current.resolve().is_relative_to(root), 'Input escaped its root')
    return current


def input_bindings(root):
    root = Path(root).resolve()
    result = {}
    for path in sorted(root.rglob('*')):
        require(not path.is_symlink(), 'Symlink in input tree')
        if path.is_file():
            result[path.relative_to(root).as_posix()] = digest(path)
    return result


def validate(root):
    """Check frozen input provenance without importing a numerical engine."""
    root = Path(root).resolve()
    exp = read_json(safe(root, 'experiment.json'))
    sensors = read_json(safe(root, 'sensors.json'))
    truth = read_json(safe(root, 'targets.json'))
    provenance = read_json(safe(root, 'provenance.json'))
    require(exp['schema'] == 'dancemotion.step69.overfit_experiment.v1'
            and exp['purpose'] == 'pipeline_overfit_diagnostic', 'Unexpected experiment')
    require(exp['source_dataset_status'] == {'split_assignment': 'unassigned',
            'training_approved': False, 'source_family_count': 1}, 'Source status changed')
    require(exp['input_size'] == [640, 360] and exp['source_size'] == [1280, 720],
            'Frozen whole-frame image shape changed')
    require((exp['seed'], exp['steps'], exp['midpoint_step'], exp['learning_rate'])
            == (69, 2000, 1000, 0.001), 'Frozen optimization budget changed')
    require(exp['fit_criteria'] == {'mean_error_px_at_most': 2.0, 'max_error_px_at_most': 8.0},
            'Frozen fit criterion changed')
    names = exp['joint_names']
    require(len(names) == len(set(names)) == 32, 'Expected complete 32-joint output')
    require(truth['joint_names'] == names and truth['skeleton_edges'] == exp['skeleton_edges'],
            'Target ordering or skeleton differs')
    rows = truth['rows']
    require(isinstance(sensors, list) and len(sensors) == len(rows) == exp['sample_count'] == 20,
            'Expected exactly twenty fit observations')
    require([x['sample_id'] for x in sensors] == [x['sample_id'] for x in rows]
            and len({x['sample_id'] for x in sensors}) == 20, 'Missing, duplicated, or reordered association')
    require(len({x['image_path'] for x in sensors}) == 20, 'Image path reused')
    require(len({x['world_sample_id'] for x in rows}) == 4 and len({x['episode_id'] for x in rows}) == 2,
            'Source worlds or episodes merged')
    require(provenance['schema'] == 'dancemotion.step69.portable_input_provenance.v1', 'Provenance schema changed')
    ancestors = set(provenance['common_experiment_ancestors'])
    require(len(ancestors) == 2 and all(x.startswith('experiment:') for x in ancestors),
            'Missing common source family')
    annotations = {}
    for original, asset in provenance['original_annotations'].items():
        path = safe(root, asset['path'])
        require(digest(path) == asset['sha256'] == provenance['source_bindings_sha256'][original],
                'Original annotation bytes changed: ' + original)
        annotations[original] = read_json(path)
    require(len(annotations) == 4, 'Expected the four original capture annotations')
    episodes = {x['case']: x for x in provenance['episodes']}
    selected = {'synchronous': [251, 551], 'cross_phase': [412, 551]}
    require(exp['selection'] == selected and set(episodes) == set(selected), 'Selection changed')
    proofs = {}
    require(set(provenance['original_catalog_proofs']) == set(selected), 'Missing original Catalog proof')
    for case, asset in provenance['original_catalog_proofs'].items():
        path = safe(root, asset['path'])
        require(digest(path) == asset['sha256'] == provenance['source_bindings_sha256'][asset['original_path']],
                'Original Catalog proof bytes changed')
        proof = read_json(path)
        require(proof['schema'] == 'dancemotion.step68.surface_catalog_proof.v1'
                and proof['status'] == 'RECORDED_MOTION_SURFACE_CATALOG_VERIFIED'
                and proof['case'] == case and proof['split_assignment'] == 'unassigned'
                and proof['episode_id'] == episodes[case]['episode_id']
                and proof['lineage_tokens'] == episodes[case]['lineage_tokens'], 'Catalog source identity differs')
        proofs[case] = {frame['source_frame']: frame for frame in proof['frames']}
    expected = [(case, frame, camera) for case in ('synchronous', 'cross_phase')
                for frame in selected[case] for camera in exp['camera_order']]
    require([(x['case'], x['source_frame'], x['camera_id']) for x in rows] == expected,
            'Frozen case/frame/camera order changed')
    for sensor, row in zip(sensors, rows):
        require(set(sensor) == {'sample_id', 'image_path', 'width', 'height', 'png_sha256'},
                'Unexpected metadata in portable sensor table')
        require([sensor['width'], sensor['height']] == exp['source_size'], 'Original image size changed')
        path = safe(root, sensor['image_path'])
        require(digest(path) == sensor['png_sha256'], 'Original PNG bytes changed: ' + sensor['image_path'])
        ann = annotations[row['annotation_path']]
        require(ann['joint_names'] == names and ann['skeleton_edges'] == exp['skeleton_edges'],
                'Original joint contract differs')
        require(type(row['image_index']) is int and 0 <= row['image_index'] < len(ann['images']),
                'Invalid original image pointer')
        image = ann['images'][row['image_index']]
        require(row['person_index'] == 0 and len(image['people']) == 1,
                'This diagnostic requires the original singleton target')
        person = image['people'][0]
        require(person['id'] == row['actor_id'] == 'dancer_001', 'Target identity changed')
        require((image['source_frame'], image['camera_id'], image['time_seconds'], image['path'])
                == (row['source_frame'], row['camera_id'], row['timestamp_s'], row['original_image_path']),
                'Compact target detached from original observation')
        require(image['file']['sha256'] == sensor['png_sha256']
                == provenance['source_bindings_sha256'][image['path']], 'PNG and annotation detached')
        require((image['file']['width'], image['file']['height']) == (sensor['width'], sensor['height']),
                'Annotation image size differs')
        xy = [person['joints'][joint]['pixel_xy'] for joint in names]
        require(row['pixel_xy'] == xy, 'Target coordinates differ from original annotation')
        require(len(xy) == 32 and all(len(p) == 2 and all(type(v) in (int, float) and math.isfinite(v)
                for v in p) for p in xy), 'Invalid complete target coordinates')
        episode = episodes[row['case']]
        require(row['episode_id'] == episode['episode_id'] and row['lineage_tokens'] == episode['lineage_tokens']
                and {x for x in row['lineage_tokens'] if x.startswith('experiment:')} == ancestors,
                'Shared source ancestry changed')
        frame_proof = proofs[row['case']][row['source_frame']]
        views = [v for v in frame_proof['views'] if v['camera_id'] == row['camera_id']]
        require(frame_proof['world_sample_id'] == row['world_sample_id']
                and frame_proof['timestamp_s'] == row['timestamp_s']
                and frame_proof['complete_actor_ids'] == [row['actor_id']]
                and len(views) == 1, 'World or actor differs from original Catalog proof')
        view = views[0]
        require(view['observation_id'] == row['sample_id'] and view['png_sha256'] == sensor['png_sha256']
                and view['png_path'] == row['original_image_path']
                and (view['width'], view['height']) == (sensor['width'], sensor['height']),
                'Observation differs from original Catalog proof')
    return {'experiment': exp, 'sensors': sensors, 'rows': rows, 'provenance': provenance}


def decode(root):
    """Return genuine RGB arrays and separate native-pixel targets.

Returns images uint8[N,360,640,3], targets_xy float64[N,32,2], rows,
experiment and sensors in the same frozen order. No Torch import occurs here.
"""
    data = validate(root)
    import numpy as np
    from PIL import Image
    images = []
    size = tuple(data['experiment']['input_size'])
    for sensor in data['sensors']:
        path = safe(root, sensor['image_path'])
        with Image.open(path) as im:
            require(im.format == 'PNG' and im.mode == 'RGB'
                    and im.size == (sensor['width'], sensor['height']), 'Unexpected original PNG format')
            im.verify()
        with Image.open(path) as im:
            im.load()
            images.append(np.asarray(im.resize(size, resample=Image.Resampling.BILINEAR), dtype=np.uint8).copy())
    data['images'] = np.stack(images)
    data['targets_xy'] = np.asarray([row['pixel_xy'] for row in data['rows']], dtype=np.float64)
    require(data['images'].shape == (20, 360, 640, 3)
            and data['targets_xy'].shape == (20, 32, 2), 'Decoded shape changed')
    return data


def calculate_metrics(pred_xy, targets_xy, joint_names, rows):
    """Euclidean error in original 1280x720 image pixels, including every joint."""
    import numpy as np
    predicted, truth = np.asarray(pred_xy, dtype=np.float64), np.asarray(targets_xy, dtype=np.float64)
    require(predicted.shape == truth.shape == (len(rows), len(joint_names), 2), 'Metric shape differs')
    require(np.isfinite(predicted).all() and np.isfinite(truth).all(), 'Nonfinite prediction or target')
    distances = np.linalg.norm(predicted - truth, axis=2)

    def summary(values):
        a = np.asarray(values, dtype=np.float64)
        return {'joint_observations': int(a.size), 'mean_error_px': float(a.mean()),
                'median_error_px': float(np.median(a)),
                'p95_error_px': float(np.quantile(a, 0.95, method='linear')),
                'max_error_px': float(a.max()),
                'mean_squared_euclidean_error_px2': float(np.mean(a * a))}

    result = summary(distances)
    result['per_image'] = [{'sample_id': row['sample_id'], 'case': row['case'],
                            'source_frame': row['source_frame'], 'camera_id': row['camera_id'],
                            **summary(distances[i])} for i, row in enumerate(rows)]
    result['per_joint'] = [{'joint_name': name, **summary(distances[:, j])}
                           for j, name in enumerate(joint_names)]
    result['per_case'] = {case: summary(distances[[i for i, r in enumerate(rows) if r['case'] == case]])
                          for case in sorted({r['case'] for r in rows})}
    result['per_camera'] = {camera: summary(distances[[i for i, r in enumerate(rows) if r['camera_id'] == camera]])
                            for camera in sorted({r['camera_id'] for r in rows})}
    return result


def baselines(data):
    import numpy as np
    truth, rows = data['targets_xy'], data['rows']
    names = data['experiment']['joint_names']
    global_mean = np.broadcast_to(truth.mean(axis=0, keepdims=True), truth.shape).copy()
    by_camera = np.empty_like(truth)
    for camera in sorted({r['camera_id'] for r in rows}):
        indices = [i for i, row in enumerate(rows) if row['camera_id'] == camera]
        by_camera[indices] = truth[indices].mean(axis=0, keepdims=True)
    return {
        'global_fit_mean_pose': {'scope': 'Constant pose computed from these twenty fit targets; resubstitution only.',
                                **calculate_metrics(global_mean, truth, names, rows)},
        'supervision_only_per_camera_mean_pose': {
            'scope': 'Diagnostic reference using true camera IDs and fit targets. Camera IDs are not CNN inputs. '
                     'This exposes the strength of camera-specific pose memorization; it is not an image-only baseline.',
            **calculate_metrics(by_camera, truth, names, rows)},
    }
