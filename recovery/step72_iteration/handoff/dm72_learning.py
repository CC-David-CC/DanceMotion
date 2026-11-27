"""Frozen Step72 data-coverage experiment, using the original Step69 learner.

Only RGB reaches the network. Metadata defines immutable sample membership,
batch association, provenance and measurements. It is never a model input.
Reserved recordings remain a within-family diagnostic, not independent families.
"""
from __future__ import annotations

import copy
from collections import Counter
import hashlib
import importlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import random
import sys
from types import SimpleNamespace

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch


SOURCE_SHA256 = '0ecf0369e3bc306a5c9af042c2695319490050633d4c70a72c1886e308ba1b76'
CHECKPOINT_SCHEMA = 'dancemotion.step72.coverage_checkpoint.v1'
PREDICTION_SCHEMA = 'dancemotion.step72.predictions.v1'
BRANCHES = ('narrow', 'broad')
TRAIN_CASES = ('synchronous', 'cross_phase')
RESERVED_CASES = ('left', 'right')
CAMERAS = ('room_NE', 'room_NW', 'room_SW', 'room_SE', 'camera_sweep_001')
HANDS = ('left_wrist', 'left_palm', 'left_fingertip',
         'right_wrist', 'right_palm', 'right_fingertip')
FIT_FRAMES = {'synchronous': (251, 551), 'cross_phase': (412, 551)}
OLD_ANCHORS = {'synchronous': (1, 251, 351, 551, 901, 1401),
               'cross_phase': (1, 351, 412, 551, 901, 1401)}
READBACK_ATOL_PX = 0.002


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def read_json(path):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, 'Duplicate JSON key: ' + key)
            result[key] = value
        return result

    def bad(value):
        raise ValueError('Nonfinite JSON constant: ' + value)

    value = json.loads(Path(path).read_bytes(), object_pairs_hook=pairs, parse_constant=bad)
    # Re-encoding also rejects finite-looking JSON literals that overflow float.
    encoded(value)
    return value


def write_json(path, value):
    path = Path(path)
    require(not path.is_symlink(), 'Symlink output refused: ' + str(path))
    raw = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode('utf-8')
    with path.open('xb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def safe_file(root, name):
    require(isinstance(name, str) and name and '\\' not in name and '\0' not in name,
            'Expected an ordinary relative input path')
    relative = PurePosixPath(name)
    require(not relative.is_absolute() and str(relative) == name
            and all(part not in ('', '.', '..') for part in name.split('/')),
            'Unsafe relative input path: ' + name)
    path = Path(root)
    require(not path.is_symlink(), 'Symlink root refused')
    for part in relative.parts:
        path /= part
        require(not path.is_symlink(), 'Symlink input refused: ' + name)
    require(path.is_file(), 'Missing ordinary input: ' + str(path))
    return path


def bind_reference(root):
    reference = Path(root).resolve() / 'reference'
    require(reference.is_dir() and not reference.is_symlink(), 'Missing ordinary Step69 reference')
    sys.path.insert(0, str(reference))
    modules = {}
    for name in ('dm69_data', 'dm69_model', 'dm69_train'):
        module = importlib.import_module(name)
        require(Path(module.__file__).resolve() == reference / (name + '.py'),
                'A foreign module replaced the immutable reference: ' + name)
        modules[name] = module
    return SimpleNamespace(root=reference, data=modules['dm69_data'],
                           model=modules['dm69_model'], train=modules['dm69_train'])


def experiment(root):
    value = read_json(safe_file(root, 'experiment.json'))
    required = {'schema': 'dancemotion.step72.coverage_experiment.v1',
                'source_checkpoint': 'reference/results/final.pt',
                'source_checkpoint_sha256': SOURCE_SHA256,
                'starting_step': 2000, 'additional_updates': 2000, 'final_step': 4000,
                'batch_size': 20, 'learning_rate': 0.001, 'seed': 69, 'sampling_seed': 72,
                'branches': list(BRANCHES), 'source_step69_fit_goal_met': False,
                'source_family_count': 1, 'split_assignment': 'unassigned',
                'independent_generalization_test': False, 'source_training_approval_changed': False}
    for key, expected in required.items():
        require(type(value.get(key)) is type(expected) and value[key] == expected,
                'Frozen Step72 experiment setting changed: ' + key)
    require(value.get('selection_file') == 'selection.json'
            and value.get('selection_file_sha256') == sha(safe_file(root, 'selection.json')),
            'Frozen source-frame selection binding changed')
    return value


def validate_dataset(root, reference):
    """Validate all associations and geometry before decoding selected RGB rows."""
    data = read_json(safe_file(root, 'dataset.json'))
    require(data.get('schema') == 'dancemotion.step72.dataset.v1', 'Unexpected dataset schema')
    selection = read_json(safe_file(root, experiment(root)['selection_file']))
    require(selection.get('schema') == 'dancemotion.step72.coverage_selection.v1'
            and selection.get('source_family_split_assignment') == 'unassigned'
            and set(selection['cases']) == set(TRAIN_CASES + RESERVED_CASES),
            'The frozen within-family source selection changed')
    require([data.get(k) for k in ('width', 'height', 'input_width', 'input_height')]
            == [1280, 720, 640, 360], 'Image/preprocessing dimensions changed')
    original = reference.data.validate(reference.root / 'input')
    names = original['experiment']['joint_names']
    require(data.get('joint_names') == names and data.get('skeleton_edges')
            == original['experiment']['skeleton_edges'], 'Original complete joint contract changed')
    require(tuple(original['experiment']['camera_order']) == CAMERAS, 'Original camera order changed')
    rows = data.get('rows')
    require(isinstance(rows, list) and len(rows) == 500, 'Expected 320 training, 160 reserved and 20 historical rows')
    require(len({row['sample_id'] for row in rows}) == 500, 'Sample ID repeated')
    require(len({row['image_path'] for row in rows}) == 500, 'Image path repeated across observations')
    require(Counter(row['role'] for row in rows) == {'training': 320, 'reserved': 160, 'historical': 20},
            'Frozen cohort counts changed')
    states = {}
    associations = set()
    for row in rows:
        for key in ('sample_id', 'case_id', 'camera_id', 'world_state_id', 'image_path', 'image_sha256'):
            require(isinstance(row.get(key), str) and row[key], 'Missing row identity: ' + key)
        require(row['camera_id'] in CAMERAS, 'Unexpected camera')
        require(type(row.get('source_frame')) is int and 1 <= row['source_frame'] <= 1401,
                'Invalid native source frame')
        require(type(row.get('source_time_s')) in (int, float)
                and abs(row['source_time_s'] - (row['source_frame'] - 1) / 100.0) <= 1e-7,
                'Frame/time association changed')
        require(type(row.get('narrow_fit')) is bool, 'narrow_fit must be an explicit boolean')
        expected_fit = row['role'] == 'training' and row['case_id'] in TRAIN_CASES \
            and row['source_frame'] in FIT_FRAMES[row['case_id']]
        require(row['narrow_fit'] is expected_fit, 'The original four training states were redefined')
        require(row['case_id'] in (RESERVED_CASES if row['role'] == 'reserved' else TRAIN_CASES),
                'A source recording crossed its frozen experiment role')
        if row['role'] == 'reserved':
            require(row['source_frame'] >= 301, 'Reserved selection must be at or after 3.00 seconds')
            require(type(row.get('nearest_training_pose_rms_m')) in (int, float)
                    and math.isfinite(row['nearest_training_pose_rms_m'])
                    and row['nearest_training_pose_rms_m'] >= 0.0, 'Missing reserved pose-distance audit')
        else:
            require(row.get('nearest_training_pose_rms_m') is None, 'Unexpected reserved novelty value')
        xy = np.asarray(row['pixel_xy'], dtype=np.float64)
        xyz = np.asarray(row['joint_world_xyz'], dtype=np.float64)
        require(xy.shape == (32, 2) and xyz.shape == (32, 3)
                and np.isfinite(xy).all() and np.isfinite(xyz).all(), 'Incomplete/nonfinite joint labels')
        path = safe_file(root, row['image_path'])
        require(len(row['image_sha256']) == 64 and sha(path) == row['image_sha256'],
                'Image bytes detached from dataset: ' + row['sample_id'])
        key = (row['role'], row['case_id'], row['source_frame'], row['camera_id'])
        require(key not in associations, 'A native observation is repeated')
        associations.add(key)
        states.setdefault((row['role'], row['world_state_id']), []).append(row)
    expected_state_counts = {'training': 64, 'reserved': 32, 'historical': 4}
    require(Counter(role for role, _ in states) == expected_state_counts, 'World-state counts changed')
    for (role, _), members in states.items():
        first = members[0]
        require(len(members) == 5 and {r['camera_id'] for r in members} == set(CAMERAS),
                'Every sampled world state must have all five cameras')
        for row in members[1:]:
            require(all(row[key] == first[key] for key in ('case_id', 'source_frame', 'source_time_s',
                                                         'narrow_fit', 'nearest_training_pose_rms_m')),
                    'Views disagree about their shared world state')
            require(np.max(np.abs(np.asarray(row['joint_world_xyz'])
                                  - np.asarray(first['joint_world_xyz']))) <= 1e-10,
                    'Views disagree about the native 3D state')
    for case in TRAIN_CASES:
        selected = {r['source_frame'] for r in rows if r['role'] == 'training' and r['case_id'] == case}
        require(len(selected) == 32 and set(OLD_ANCHORS[case]) <= selected,
                'Training panel lost an existing anchor or changed its frozen count')
    for case in RESERVED_CASES:
        require(len({r['source_frame'] for r in rows if r['role'] == 'reserved' and r['case_id'] == case}) == 16,
                'Reserved recording sample count changed')
    for case, declared in selection['cases'].items():
        role = 'training' if case in TRAIN_CASES else 'reserved'
        require(declared['role'] == ('train' if role == 'training' else 'reserved'),
                'A frozen recording selection changed its diagnostic role')
        actual_frames = sorted({row['source_frame'] for row in rows
                                if row['role'] == role and row['case_id'] == case})
        require(actual_frames == declared['source_frames'],
                'Captured panel differs from the exact frozen source-frame selection: ' + case)
    require(sum(r['narrow_fit'] for r in rows) == 20, 'Narrow fit cohort is not the original four states')
    source_map = {(r['case'], r['source_frame'], r['camera_id']): (r, sensor)
                  for r, sensor in zip(original['rows'], original['sensors'])}
    for row in rows:
        if row['role'] == 'historical':
            source, sensor = source_map[(row['case_id'], row['source_frame'], row['camera_id'])]
            require(row['image_sha256'] == sensor['png_sha256'] and row['pixel_xy'] == source['pixel_xy'],
                    'Historical image or original target bytes were redefined')
    # This uses the selected 64 training states only; no learner predictions.
    root_joint = names.index('pelvis')
    training = np.asarray([members[0]['joint_world_xyz'] for (role, _), members in states.items()
                           if role == 'training'], dtype=np.float64)
    training -= training[:, root_joint:root_joint + 1, :]
    novelty_rechecks = []
    for (role, world_id), members in states.items():
        if role != 'reserved':
            continue
        pose = np.asarray(members[0]['joint_world_xyz'], dtype=np.float64)
        pose -= pose[root_joint:root_joint + 1]
        distance = np.sqrt(np.mean(np.sum((training - pose[None]) ** 2, axis=-1), axis=-1))
        observed = float(distance.min())
        declared = members[0]['nearest_training_pose_rms_m']
        require(abs(observed - declared) <= 1e-9, 'Reserved pose-distance metadata detached from selected training geometry')
        novelty_rechecks.append({'world_state_id': world_id, 'declared_rms_m': declared,
                                 'recomputed_rms_m': observed, 'absolute_difference_m': abs(observed - declared)})
    return SimpleNamespace(document=data, rows=rows, joint_names=names, states=states,
                           original=original, novelty_rechecks=novelty_rechecks)


def ordered_rows(dataset, *, role, narrow=False):
    cases = RESERVED_CASES if role == 'reserved' else TRAIN_CASES
    rows = [row for row in dataset.rows if row['role'] == role and (not narrow or row['narrow_fit'])]
    return sorted(rows, key=lambda row: (cases.index(row['case_id']), row['source_frame'],
                                        CAMERAS.index(row['camera_id'])))


def decode_rows(root, rows):
    """The original whole-frame Pillow bilinear RGB path, without target crops."""
    from PIL import Image
    images = []
    for row in rows:
        path = safe_file(root, row['image_path'])
        require(sha(path) == row['image_sha256'], 'Image changed before decoding')
        with Image.open(path) as image:
            require(image.format == 'PNG' and image.mode == 'RGB' and image.size == (1280, 720),
                    'Expected an original 1280x720 RGB PNG')
            image.verify()
        with Image.open(path) as image:
            image.load()
            images.append(np.asarray(image.resize((640, 360), resample=Image.Resampling.BILINEAR),
                                     dtype=np.uint8).copy())
    raw = np.stack(images)
    labels = np.asarray([row['pixel_xy'] for row in rows], dtype=np.float64)
    require(raw.shape == (len(rows), 360, 640, 3) and labels.shape == (len(rows), 32, 2),
            'Decoded data shape changed')
    return raw, labels


def tensors_from_arrays(raw, labels, device):
    # Preserve Step69's exact order: transfer float32, then divide on the device.
    rgb = torch.from_numpy(np.ascontiguousarray(raw)).permute(0, 3, 1, 2).contiguous().to(
        device=device, dtype=torch.float32)
    rgb.div_(255.0)
    target = torch.from_numpy(np.ascontiguousarray(labels / 1280.0, dtype=np.float32)).to(device)
    require(torch.isfinite(rgb).all().item() and torch.isfinite(target).all().item(), 'Nonfinite tensors')
    return rgb, target


def array_record(value):
    array = np.ascontiguousarray(np.asarray(value))
    require(np.isfinite(array).all(), 'Nonfinite numerical input')
    return {'shape': list(array.shape), 'dtype': str(array.dtype), 'bytes': int(array.nbytes),
            'sha256': hashlib.sha256(array.tobytes(order='C')).hexdigest()}


def tensor_record(value):
    return array_record(value.detach().cpu().contiguous().numpy())


def input_tensor_bindings(raw, labels, images, targets):
    return {'decoded_rgb_uint8_nhwc': array_record(raw),
            'normalized_rgb_float32_nchw': tensor_record(images),
            'normalized_targets_float32_njc': tensor_record(targets),
            'native_targets_float64_njc': array_record(labels)}


def state_digest(value):
    """Logical values, independent of tensor storage/device or pickle layout."""
    def describe(item):
        if isinstance(item, torch.Tensor):
            return {'kind': 'tensor', **tensor_record(item)}
        if isinstance(item, dict):
            keys = sorted(item, key=lambda key: (type(key).__name__, repr(key)))
            return {'kind': 'dict', 'items': [[describe(key), describe(item[key])] for key in keys]}
        if isinstance(item, (list, tuple)):
            return {'kind': type(item).__name__, 'items': [describe(child) for child in item]}
        require(item is None or type(item) in (bool, int, float, str), 'Unexpected numerical-state type')
        if type(item) is float:
            require(math.isfinite(item), 'Nonfinite numerical-state scalar')
        return {'kind': type(item).__name__, 'value': item}
    return hashlib.sha256(encoded(describe(value))).hexdigest()


def implementation_bindings(root):
    return {name: sha(safe_file(root, name)) for name in
            ('dm72_learning.py', 'dm72_worker.py', 'dm72_verify.py')}


def current_bindings(ctx):
    return {'dataset_sha256': sha(safe_file(ctx.root, 'dataset.json')),
            'experiment_sha256': sha(safe_file(ctx.root, 'experiment.json')),
            'selection_sha256': sha(safe_file(ctx.root, 'selection.json')),
            'source_checkpoint_sha256': sha(safe_file(ctx.root, 'reference/results/final.pt')),
            'reference_inputs': ctx.reference.train.input_bindings(ctx.reference.root / 'input'),
            'reference_implementation_sha256': ctx.reference.train.implementation_bindings(),
            'source_predictions_sha256': sha(safe_file(ctx.root, 'reference/results/predictions.json')),
            'source_verification_sha256': sha(safe_file(ctx.root, 'reference/results/verification.json')),
            'source_run_report_sha256': sha(safe_file(ctx.root, 'reference/results/run_report.json')),
            'step72_implementation_sha256': implementation_bindings(ctx.root),
            'images_sha256': {row['image_path']: sha(safe_file(ctx.root, row['image_path']))
                              for row in ctx.dataset.rows}}


def make_schedule(dataset, dataset_sha256):
    """Independent local RNG; neither model RNG nor results choose sample order."""
    training = ordered_rows(dataset, role='training')
    states = {case: [] for case in TRAIN_CASES}
    state_samples = {}
    for row in training:
        world = row['world_state_id']
        if world not in state_samples:
            states[row['case_id']].append(world)
            state_samples[world] = []
        state_samples[world].append(row['sample_id'])
    require(all(len(values) == 32 for values in states.values()), 'Schedule requires32 states per recording')
    narrow_states = list(dict.fromkeys(row['world_state_id'] for row in
                                      ordered_rows(dataset, role='training', narrow=True)))
    require(len(narrow_states) == 4, 'Narrow schedule requires four complete states')
    generator = random.Random(72)
    batches = []
    for _ in range(125):
        shuffled = {case: generator.sample(states[case], len(states[case])) for case in TRAIN_CASES}
        for index in range(16):
            batches.append([world for case in TRAIN_CASES
                            for world in shuffled[case][2 * index:2 * index + 2]])
    require(len(batches) == 2000 and Counter(world for batch in batches for world in batch)
            == {world: 125 for world in state_samples}, 'Broad schedule exposure balance changed')
    return {'schema': 'dancemotion.step72.frozen_schedule.v1',
            'dataset_sha256': dataset_sha256, 'sampling_seed': 72,
            'algorithm': 'stdlib_random_sample_per_recording_each_pass; two_states_per_recording; all_five_views',
            'camera_order': list(CAMERAS), 'case_order': list(TRAIN_CASES),
            'batch_size': 20, 'additional_updates': 2000, 'image_exposures_per_branch': 40000,
            'state_sample_ids': state_samples,
            'narrow': {'batch_world_state_ids': narrow_states, 'repeat_count': 2000,
                       'exposures_per_world_state': 2000},
            'broad': {'passes': 125, 'batches_per_pass': 16,
                      'batch_world_state_ids': batches, 'exposures_per_world_state': 125},
            'reserved_rows_used_for_schedule': False}


def freeze_schedule(root, dataset):
    path = Path(root) / 'results' / 'schedule.json'
    require(path.parent.is_dir() and not path.parent.is_symlink(), 'Driver must create ordinary results directory')
    expected = make_schedule(dataset, sha(safe_file(root, 'dataset.json')))
    if path.exists():
        require(not path.is_symlink() and read_json(path) == expected, 'The frozen schedule changed')
    else:
        require(not any((Path(root) / 'results' / branch / name).exists()
                        for branch in BRANCHES for name in ('curve.jsonl', 'final.pt', 'report.json')),
                'Cannot create a schedule after a branch has started updating')
        write_json(path, expected)
    return expected, sha(path)


def batch_indices(schedule, branch, sample_ids):
    lookup = {sample: index for index, sample in enumerate(sample_ids)}
    state_batches = ([schedule['narrow']['batch_world_state_ids']] * 2000 if branch == 'narrow'
                     else schedule['broad']['batch_world_state_ids'])
    indices = [[lookup[sample] for state in states for sample in schedule['state_sample_ids'][state]]
               for states in state_batches]
    require(len(indices) == 2000 and all(len(batch) == len(set(batch)) == 20 for batch in indices),
            'Batch membership is incomplete or duplicated')
    expected_exposures = 2000 if branch == 'narrow' else 125
    require(Counter(index for batch in indices for index in batch)
            == {index: expected_exposures for index in range(len(sample_ids))}, 'Sample exposure count changed')
    return indices


def validate_adam(state, model, step):
    require(len(state['param_groups']) == 1, 'Unexpected Adam parameter grouping')
    group = state['param_groups'][0]
    for key, expected in {'lr': 0.001, 'betas': (0.9, 0.999), 'eps': 1e-8,
                          'weight_decay': 0.0, 'amsgrad': False, 'maximize': False,
                          'foreach': False, 'fused': False}.items():
        require(group.get(key) == expected, 'Frozen Adam setting changed: ' + key)
    require(len(state['state']) == len(list(model.parameters())) and all(
        float(value['step'].detach().cpu().item()) == step for value in state['state'].values()),
        'Adam moment/counter state is incomplete or at the wrong update')


def prepare(root, branch, device_name):
    """Restore the actual checkpoint without changing data or running an update."""
    root = Path(root).resolve()
    require(branch in BRANCHES and device_name in ('cpu', 'cuda:0'), 'Unknown branch or device')
    ref = bind_reference(root)
    exp = experiment(root)
    dataset = validate_dataset(root, ref)
    schedule, schedule_sha = freeze_schedule(root, dataset)
    source_path = safe_file(root, exp['source_checkpoint'])
    require(sha(source_path) == SOURCE_SHA256, 'Source checkpoint bytes changed')
    source_verification = read_json(ref.root / 'results/verification.json')
    require(source_verification['status'] == 'STEP69_FINAL_CHECKPOINT_VERIFIED'
            and source_verification['fit_goal_met'] is False
            and source_verification['final_checkpoint_sha256'] == SOURCE_SHA256
            and source_verification['final_prediction_json_sha256'] == sha(ref.root / 'results/predictions.json'),
            'Original failed-fit evidence changed')
    original_ids = [row['sample_id'] for row in dataset.original['rows']]
    source = ref.train.load_checkpoint(source_path, bindings=ref.train.input_bindings(ref.root / 'input'),
                                       code=ref.train.implementation_bindings(), sample_ids=original_ids, step=2000)
    device, runtime = ref.train.setup_runtime(device_name)
    rows = ordered_rows(dataset, role='training', narrow=branch == 'narrow')
    raw, labels = decode_rows(root, rows)
    images, targets = tensors_from_arrays(raw, labels, device)
    model = ref.model.build_model().to(device)
    model.load_state_dict(source['model_state'], strict=True)
    optimizer = ref.train.optimizer_for(model)
    optimizer.load_state_dict(copy.deepcopy(source['optimizer_state']))
    model_check = ref.train.compare_tree(source['model_state'], model.state_dict(), atol=0.0, rtol=0.0)
    adam_check = ref.train.compare_tree(source['optimizer_state'], optimizer.state_dict(), atol=0.0, rtol=0.0)
    validate_adam(optimizer.state_dict(), model, 2000)
    torch.set_rng_state(source['rng_state']['cpu'].cpu())
    if device.type == 'cuda':
        require(isinstance(source['rng_state']['selected_cuda'], torch.Tensor), 'Missing source CUDA RNG')
        torch.cuda.set_rng_state(source['rng_state']['selected_cuda'].cpu(), device)
    ids = [row['sample_id'] for row in rows]
    numerical_indices = torch.tensor(batch_indices(schedule, branch, ids), dtype=torch.long, device=device)
    ctx = SimpleNamespace(root=root, reference=ref, experiment=exp, dataset=dataset, branch=branch,
                          device=device, runtime=runtime, rows=rows, sample_ids=ids,
                          raw=raw, labels=labels, images=images, targets=targets,
                          model=model, optimizer=optimizer, source=source,
                          schedule=schedule, schedule_sha256=schedule_sha,
                          batch_indices=numerical_indices, completed_updates=0)
    ctx.bindings = current_bindings(ctx)
    ctx.tensor_bindings = input_tensor_bindings(raw, labels, images, targets)
    ctx.initial_state = {'model_sha256': state_digest(model.state_dict()),
                         'adam_sha256': state_digest(optimizer.state_dict()),
                         'active_rng_sha256': state_digest(ref.train.rng_state(device)),
                         'model_matches_source_exactly': model_check,
                         'adam_matches_source_exactly': adam_check,
                         'cpu_rng_restored': True, 'source_cuda_rng_applied': device.type == 'cuda',
                         'learning_rate_changed': False}
    return ctx


def predict_batched(reference, model, images):
    chunks = [reference.train.predict_normalized(model, images[start:start + 20])
              for start in range(0, len(images), 20)]
    result = torch.cat(chunks, dim=0)
    require(tuple(result.shape) == (len(images), 32, 2) and torch.isfinite(result).all().item(),
            'Incomplete model prediction')
    return result


def native_xy(prediction):
    require(prediction.ndim == 3 and tuple(prediction.shape[1:]) == (32, 2)
            and prediction.dtype == torch.float32 and torch.isfinite(prediction).all().item(),
            'Unexpected prediction tensor')
    return prediction.detach().cpu().to(torch.float64).numpy() * 1280.0


def distance_stats(distances):
    values = np.asarray(distances, dtype=np.float64)
    require(values.size and np.isfinite(values).all(), 'Missing/nonfinite distances')
    return {'joint_observations': int(values.size), 'mean_error_px': float(values.mean()),
            'median_error_px': float(np.median(values)),
            'p95_error_px': float(np.quantile(values, 0.95, method='linear')),
            'max_error_px': float(values.max()),
            'mean_squared_euclidean_error_px2': float(np.mean(values * values)),
            'above_8px_count': int(np.count_nonzero(values > 8.0))}


def measurements(rows, predicted_xy, joint_names):
    truth = np.asarray([row['pixel_xy'] for row in rows], dtype=np.float64)
    prediction = np.asarray(predicted_xy, dtype=np.float64)
    require(prediction.shape == truth.shape == (len(rows), 32, 2)
            and np.isfinite(prediction).all(), 'Measurement shape/values differ')
    error = np.linalg.norm(prediction - truth, axis=-1)
    moving = np.asarray([row['camera_id'] == 'camera_sweep_001' for row in rows])
    hand_indices = [joint_names.index(name) for name in HANDS]
    groups = {'all': distance_stats(error), 'fixed': distance_stats(error[~moving]),
              'moving': distance_stats(error[moving]), 'hands': distance_stats(error[:, hand_indices])}
    per_case = {case: distance_stats(error[[i for i, row in enumerate(rows) if row['case_id'] == case]])
                for case in sorted({row['case_id'] for row in rows})}
    strata = {}
    for flag in ('near_neutral_5mm', 'exact_state_in_complete_training_recordings',
                 'exact_state_in_selected_training_records'):
        if all(type(row.get(flag)) is bool for row in rows):
            strata[flag] = {}
            for value in (True, False):
                indices = [i for i, row in enumerate(rows) if row[flag] is value]
                strata[flag][str(value).lower()] = ({'sample_count': len(indices),
                                                    **distance_stats(error[indices])} if indices else None)
    return {'sample_count': len(rows), 'world_state_count': len({r['world_state_id'] for r in rows}),
            'groups': groups, 'per_case': per_case,
            'equal_case_mean_error_px': float(np.mean([values['mean_error_px'] for values in per_case.values()])),
            'per_camera': {camera: distance_stats(error[[i for i, r in enumerate(rows) if r['camera_id'] == camera]])
                           for camera in CAMERAS},
            'per_joint': [{'joint_name': name, **distance_stats(error[:, j])}
                          for j, name in enumerate(joint_names)],
            'per_image': [{'sample_id': row['sample_id'], 'case_id': row['case_id'],
                           'camera_id': row['camera_id'], 'source_frame': row['source_frame'],
                           'world_state_id': row['world_state_id'], **distance_stats(error[i]),
                           'worst_joint': joint_names[int(np.argmax(error[i]))]}
                          for i, row in enumerate(rows)],
            'geometry_only_secondary_strata': strata}


def prediction_record(rows, prediction, *, model_name, step):
    xy = native_xy(prediction)
    return {'schema': PREDICTION_SCHEMA, 'model': model_name, 'step': step,
            'normalization_width_px': 1280, 'source_checkpoint_sha256': SOURCE_SHA256,
            'coordinate_system': 'continuous_top_left_image_edge_xy; pixel(i,j)_center=(i+0.5,j+0.5)',
            'rows': [{'sample_id': row['sample_id'], 'case_id': row['case_id'],
                      'camera_id': row['camera_id'], 'source_frame': row['source_frame'],
                      'source_time_s': row['source_time_s'], 'world_state_id': row['world_state_id'],
                      'role': row['role'], 'narrow_fit': row['narrow_fit'],
                      'nearest_training_pose_rms_m': row['nearest_training_pose_rms_m'],
                      'pixel_xy': points} for row, points in zip(rows, xy.tolist())]}


def checkpoint_record(ctx, prediction, step):
    require(type(step) is int and step == 2000 + ctx.completed_updates and 2000 <= step <= 4000,
            'Checkpoint update number does not match actual completed updates')
    validate_adam(ctx.optimizer.state_dict(), ctx.model, step)
    require(tuple(prediction.shape) == (len(ctx.rows), 32, 2), 'Checkpoint training prediction count changed')
    return {'schema': CHECKPOINT_SCHEMA, 'step': step, 'starting_step': 2000,
            'additional_updates_completed': ctx.completed_updates, 'branch': ctx.branch,
            'learning_rate': 0.001, 'experiment': ctx.experiment,
            'model_spec': ctx.reference.model.MODEL_SPEC, 'bindings': ctx.bindings,
            'tensor_bindings': ctx.tensor_bindings, 'initial_state': ctx.initial_state,
            'schedule_sha256': ctx.schedule_sha256,
            'completed_image_exposures': ctx.completed_updates * 20,
            'training_sample_ids': ctx.sample_ids, 'runtime': ctx.runtime,
            'model_state': ctx.reference.train.cpu_tree(ctx.model.state_dict()),
            'optimizer_state': ctx.reference.train.cpu_tree(ctx.optimizer.state_dict()),
            'rng_state': ctx.reference.train.rng_state(ctx.device),
            'training_prediction_normalized': prediction.detach().cpu().clone(),
            'reserved_prediction_performed': False}


def load_final_checkpoint(path, ctx, branch):
    value = torch.load(path, map_location='cpu', weights_only=True)
    require(value.get('schema') == CHECKPOINT_SCHEMA and value.get('step') == 4000
            and value.get('starting_step') == 2000 and value.get('additional_updates_completed') == 2000
            and value.get('completed_image_exposures') == 40000, 'Checkpoint is not a completed frozen branch')
    require(value['branch'] == branch and value['learning_rate'] == 0.001
            and value['experiment'] == ctx.experiment and value['bindings'] == ctx.bindings
            and value['model_spec'] == ctx.reference.model.MODEL_SPEC
            and value['schedule_sha256'] == ctx.schedule_sha256
            and value['reserved_prediction_performed'] is False,
            'Checkpoint detached from its frozen inputs, implementation or schedule')
    expected = [row['sample_id'] for row in ordered_rows(ctx.dataset, role='training', narrow=branch == 'narrow')]
    require(value['training_sample_ids'] == expected, 'Checkpoint training membership changed')
    validate_adam(value['optimizer_state'], ctx.model, 4000)
    return value
