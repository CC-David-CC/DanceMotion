"""One shared learning path for the two Step70 continuation conditions.

The reference Step69 implementation and inputs remain immutable. This module
binds that actual checkpoint, restores the same numerical state, and changes
only the optimizer learning rate named by the new experiment. CPU and CUDA are
runtime choices for the same calculation, not different learning protocols.
"""
from __future__ import annotations

import copy
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch


SOURCE_SHA256 = '0ecf0369e3bc306a5c9af042c2695319490050633d4c70a72c1886e308ba1b76'
CHECKPOINT_SCHEMA = 'dancemotion.step70.continuation_checkpoint.v1'
PREDICTION_SCHEMA = 'dancemotion.step70.predictions.v1'
BRANCHES = {'control': 0.001, 'lower_lr': 0.0001}
HANDS = ('left_wrist', 'left_palm', 'left_fingertip', 'right_wrist', 'right_palm', 'right_fingertip')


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


def bind_reference(root):
    reference = Path(root).resolve() / 'reference'
    require(reference.is_dir() and not reference.is_symlink(), 'Missing ordinary Step69 reference directory')
    sys.path.insert(0, str(reference))
    modules = {}
    for name in ('dm69_data', 'dm69_model', 'dm69_train'):
        module = importlib.import_module(name)
        require(Path(module.__file__).resolve() == reference / (name + '.py'),
                'A foreign module replaced the immutable reference: ' + name)
        modules[name] = module
    return SimpleNamespace(root=reference, data=modules['dm69_data'],
                           model=modules['dm69_model'], train=modules['dm69_train'])


def experiment(root, read):
    value = read(Path(root) / 'experiment.json')
    require(value['schema'] == 'dancemotion.step70.paired_rate_experiment.v1'
            and value['purpose'] == 'paired_optimizer_continuation_diagnostic', 'Unexpected continuation experiment')
    require((value['starting_step'], value['additional_updates'], value['final_step'], value['seed'],
             value['batch_size'], value['sample_count'], value['joint_observations'])
            == (2000, 2000, 4000, 69, 20, 20, 640), 'Frozen continuation budget or sample contract changed')
    require(value['branches'] == [{'name': name, 'learning_rate': rate} for name, rate in BRANCHES.items()],
            'The two learning-rate conditions changed')
    require(value['source_checkpoint'] == 'reference/results/final.pt'
            and value['source_checkpoint_sha256'] == SOURCE_SHA256, 'Original Step69 checkpoint binding changed')
    require(value['source_step69_fit_goal_met'] is False and value['source_family_count'] == 1
            and value['split_assignment'] == 'unassigned'
            and value['source_training_approval_changed'] is False
            and value['independent_generalization_test'] is False, 'Source/evaluation status changed')
    require(value['fit_criteria'] == {'mean_error_px_at_most': 2.0, 'max_error_px_at_most': 8.0},
            'Original fit target changed')
    return value


def implementation_bindings(root):
    return {name: sha(Path(root) / name) for name in
            ('dm70_learning.py', 'dm70_worker.py', 'dm70_verify.py')}


def array_record(value):
    original = np.asarray(value)
    array = np.ascontiguousarray(original)
    require(np.isfinite(array).all(), 'Nonfinite numerical input')
    return {'shape': list(original.shape), 'dtype': str(original.dtype),
            'sha256': hashlib.sha256(array.tobytes(order='C')).hexdigest(),
            'bytes': int(array.nbytes)}


def tensor_record(value):
    require(isinstance(value, torch.Tensor), 'Tensor required')
    return array_record(value.detach().cpu().contiguous().numpy())


def state_digest(value):
    """Hash logical scalar/tensor values without relying on pickle byte layout."""
    def describe(item):
        if isinstance(item, torch.Tensor):
            return {'kind': 'tensor', **tensor_record(item)}
        if isinstance(item, dict):
            keys = sorted(item, key=lambda key: (type(key).__name__, repr(key)))
            return {'kind': 'dict', 'items': [[describe(key), describe(item[key])] for key in keys]}
        if isinstance(item, (list, tuple)):
            return {'kind': type(item).__name__, 'items': [describe(child) for child in item]}
        require(item is None or type(item) in (bool, int, float, str), 'Unexpected state value type')
        if type(item) is float:
            require(math.isfinite(item), 'Nonfinite optimizer scalar')
        return {'kind': type(item).__name__, 'value': item}
    return hashlib.sha256(encoded(describe(value))).hexdigest()


def input_tensor_bindings(data, images, targets):
    return {'decoded_rgb_uint8_nhwc': array_record(data['images']),
            'normalized_rgb_float32_nchw': tensor_record(images),
            'normalized_targets_float32_njc': tensor_record(targets),
            'native_targets_float64_njc': array_record(data['targets_xy'])}


def current_bindings(ctx):
    return {'experiment_sha256': sha(ctx.root / 'experiment.json'),
            'source_checkpoint_sha256': sha(ctx.root / ctx.experiment['source_checkpoint']),
            'reference_inputs': ctx.reference.train.input_bindings(ctx.reference.root / 'input'),
            'reference_implementation_sha256': ctx.reference.train.implementation_bindings(),
            'step70_implementation_sha256': implementation_bindings(ctx.root),
            'source_predictions_sha256': sha(ctx.reference.root / 'results/predictions.json'),
            'source_verification_sha256': sha(ctx.reference.root / 'results/verification.json')}


def native_xy(prediction):
    require(prediction.shape == (20, 32, 2) and prediction.dtype == torch.float32
            and torch.isfinite(prediction).all().item(), 'Unexpected complete prediction tensor')
    return prediction.detach().cpu().to(torch.float64).numpy() * 1280.0


def prediction_record(ctx, prediction, step):
    record = ctx.reference.train.prediction_record(prediction, ctx.sample_ids, 1280, step)
    record.update(schema=PREDICTION_SCHEMA, branch=ctx.branch,
                  source_checkpoint_sha256=SOURCE_SHA256, starting_step=2000,
                  additional_updates_completed=step - 2000)
    return record


def read_prediction(path, ctx, *, step, branch=None, source=False):
    value = ctx.reference.data.read_json(path)
    require(value['schema'] == ('dancemotion.step69.predictions.v1' if source else PREDICTION_SCHEMA)
            and value['step'] == step and value['normalization_width_px'] == 1280,
            'Prediction schema, update or coordinate scale differs')
    require([row['sample_id'] for row in value['rows']] == ctx.sample_ids, 'Prediction associations changed')
    if not source:
        require(value['branch'] == branch and value['source_checkpoint_sha256'] == SOURCE_SHA256
                and value['starting_step'] == 2000 and value['additional_updates_completed'] == step - 2000,
                'Prediction continuation provenance differs')
    result = np.asarray([row['pixel_xy'] for row in value['rows']], dtype=np.float64)
    require(result.shape == (20, 32, 2) and np.isfinite(result).all(), 'Invalid prediction values')
    return result


def distance_stats(distance):
    value = np.asarray(distance, dtype=np.float64)
    require(value.size and np.isfinite(value).all(), 'Missing or nonfinite distances')
    return {'joint_observations': int(value.size), 'mean_error_px': float(value.mean()),
            'median_error_px': float(np.median(value)),
            'p95_error_px': float(np.quantile(value, .95, method='linear')),
            'max_error_px': float(value.max()),
            'mean_squared_euclidean_error_px2': float(np.mean(value * value)),
            'above_8px_count': int(np.count_nonzero(value > 8.0))}


def measurements(ctx, predicted_xy):
    """One authoritative evaluation summary; grouping metadata never enters forward."""
    truth, rows, names = ctx.data['targets_xy'], ctx.data['rows'], ctx.data['experiment']['joint_names']
    predicted_xy = np.asarray(predicted_xy, dtype=np.float64)
    full = ctx.reference.data.calculate_metrics(predicted_xy, truth, names, rows)
    error = np.linalg.norm(predicted_xy - truth, axis=-1)
    moving = np.asarray([row['camera_id'] == 'camera_sweep_001' for row in rows], dtype=bool)
    hand_indices = [names.index(name) for name in HANDS]
    groups = {'fixed': distance_stats(error[~moving]), 'moving': distance_stats(error[moving]),
              'distal_hands': distance_stats(error[:, hand_indices])}
    response = {}
    for camera in sorted({row['camera_id'] for row in rows}):
        indices = [i for i, row in enumerate(rows) if row['camera_id'] == camera]
        a, b = truth[indices], predicted_xy[indices]
        a, b = a - a.mean(axis=0, keepdims=True), b - b.mean(axis=0, keepdims=True)
        energy_a, energy_b = float(np.sum(a * a)), float(np.sum(b * b))
        response[camera] = {'sample_count': len(indices),
                            'response_gain': float(np.sum(a * b)) / energy_a if energy_a else None,
                            'target_centered_energy_px2': energy_a,
                            'predicted_centered_energy_px2': energy_b,
                            'centered_residual_sse_px2': float(np.sum((b - a) ** 2)),
                            'target_variation_rms_px': float(np.sqrt(np.mean(np.sum(a * a, axis=-1)))),
                            'predicted_variation_rms_px': float(np.sqrt(np.mean(np.sum(b * b, axis=-1))))}
    criteria = ctx.experiment['fit_criteria']
    return {'fit_metrics': full,
            'fit_goal_met': bool(full['mean_error_px'] <= criteria['mean_error_px_at_most']
                                 and full['max_error_px'] <= criteria['max_error_px_at_most']),
            'grouped_metrics': groups, 'above_8px_count': int(np.count_nonzero(error > 8.0)),
            'within_camera_response': response}


def prepare(runroot, branch, device_name):
    """Restore the real source state once; no result directory or optimizer update."""
    root = Path(runroot).resolve()
    require(branch in BRANCHES and device_name in ('cpu', 'cuda:0'), 'Unknown branch or device')
    ref = bind_reference(root)
    exp = experiment(root, ref.data.read_json)
    source_path = root / exp['source_checkpoint']
    require(sha(source_path) == SOURCE_SHA256, 'Source checkpoint bytes changed')
    source_verification = ref.data.read_json(ref.root / 'results/verification.json')
    require(source_verification['status'] == 'STEP69_FINAL_CHECKPOINT_VERIFIED'
            and source_verification['fit_goal_met'] is False
            and source_verification['final_checkpoint_sha256'] == SOURCE_SHA256
            and source_verification['final_prediction_json_sha256'] == sha(ref.root / 'results/predictions.json'),
            'Original failed fit evidence changed')
    device, runtime = ref.train.setup_runtime(device_name)
    data, images, targets = ref.train.load_tensors(ref.root / 'input', device)
    ids = [row['sample_id'] for row in data['rows']]
    source = ref.train.load_checkpoint(source_path, bindings=ref.train.input_bindings(ref.root / 'input'),
                                       code=ref.train.implementation_bindings(), sample_ids=ids, step=2000)
    require(data['experiment']['seed'] == exp['seed'] == 69, 'Source/continuation seed differs')
    model = ref.model.build_model().to(device)
    model.load_state_dict(source['model_state'], strict=True)
    optimizer = ref.train.optimizer_for(model)
    # A CPU load can otherwise retain the checkpoint tensors' storage in Adam.
    # Preserve the reference state in memory as well as preserving its file.
    optimizer.load_state_dict(copy.deepcopy(source['optimizer_state']))
    model_check = ref.train.compare_tree(source['model_state'], model.state_dict(), atol=0.0, rtol=0.0)
    adam_check = ref.train.compare_tree(source['optimizer_state'], optimizer.state_dict(), atol=0.0, rtol=0.0)
    adam_before = ref.train.cpu_tree(optimizer.state_dict())
    require(len(adam_before['param_groups']) == 1 and adam_before['param_groups'][0]['lr'] == 0.001,
            'Unexpected source Adam parameter groups')
    require(len(adam_before['state']) == len(list(model.parameters())) and all(
        float(value['step'].item()) == 2000 for value in adam_before['state'].values()),
        'Source Adam state is incomplete or not at update 2000')
    for group in optimizer.param_groups:
        group['lr'] = BRANCHES[branch]
    expected_adam = copy.deepcopy(adam_before)
    for group in expected_adam['param_groups']:
        group['lr'] = BRANCHES[branch]
    lr_only_check = ref.train.compare_tree(expected_adam, optimizer.state_dict(), atol=0.0, rtol=0.0)
    # A new cross-device experiment can restore the active generator's state.
    # CPU execution does not apply the inactive CUDA generator. No claim is made
    # that CPU updates continue the previous GPU trajectory bit-for-bit.
    torch.set_rng_state(source['rng_state']['cpu'].cpu())
    if device.type == 'cuda':
        require(isinstance(source['rng_state']['selected_cuda'], torch.Tensor), 'Missing source CUDA RNG state')
        torch.cuda.set_rng_state(source['rng_state']['selected_cuda'].cpu(), device)
    ctx = SimpleNamespace(root=root, reference=ref, experiment=exp, branch=branch,
                          learning_rate=BRANCHES[branch], device=device, runtime=runtime,
                          data=data, images=images, targets=targets, sample_ids=ids,
                          model=model, optimizer=optimizer, source=source)
    ctx.bindings = current_bindings(ctx)
    ctx.tensor_bindings = input_tensor_bindings(data, images, targets)
    ctx.initial_state = {'model_sha256': state_digest(model.state_dict()),
                         'adam_before_learning_rate_sha256': state_digest(adam_before),
                         'adam_after_learning_rate_sha256': state_digest(optimizer.state_dict()),
                         'active_rng_sha256': state_digest(ref.train.rng_state(device)),
                         'model_matches_source_exactly': model_check,
                         'adam_matches_source_before_rate_exactly': adam_check,
                         'only_learning_rate_changed': lr_only_check,
                         'cpu_rng_restored': True, 'source_cuda_rng_applied': device.type == 'cuda'}
    ctx.initial_prediction = ref.train.predict_normalized(model, images)
    saved_xy = read_prediction(ref.root / 'results/predictions.json', ctx, step=2000, source=True)
    gap = native_xy(ctx.initial_prediction) - saved_xy
    ctx.source_prediction_comparison = {
        'source_runtime_device': source['runtime']['device'], 'current_runtime_device': str(device),
        'maximum_absolute_coordinate_difference_px': float(np.max(np.abs(gap))),
        'maximum_joint_euclidean_difference_px': float(np.linalg.norm(gap, axis=-1).max()),
        'mean_joint_euclidean_difference_px': float(np.linalg.norm(gap, axis=-1).mean()),
        'scope': 'Observed source-checkpoint inference in the current environment; no same-device or cross-platform equivalence is assumed.'}
    return ctx


def checkpoint_record(ctx, prediction, step):
    require(type(step) is int and 2000 <= step <= 4000, 'Invalid continuation checkpoint update')
    states = ctx.optimizer.state_dict()['state']
    require(len(states) == len(list(ctx.model.parameters())) and all(
        float(value['step'].detach().cpu().item()) == step for value in states.values()),
        'Checkpoint update number differs from actual Adam state')
    return {'schema': CHECKPOINT_SCHEMA, 'step': step, 'starting_step': 2000,
            'additional_updates_completed': step - 2000, 'branch': ctx.branch,
            'learning_rate': ctx.learning_rate, 'experiment': ctx.experiment,
            'model_spec': ctx.reference.model.MODEL_SPEC, 'bindings': ctx.bindings,
            'tensor_bindings': ctx.tensor_bindings, 'initial_state': ctx.initial_state,
            'sample_ids': ctx.sample_ids, 'runtime': ctx.runtime,
            'model_state': ctx.reference.train.cpu_tree(ctx.model.state_dict()),
            'optimizer_state': ctx.reference.train.cpu_tree(ctx.optimizer.state_dict()),
            'rng_state': ctx.reference.train.rng_state(ctx.device),
            'prediction_normalized': prediction.detach().cpu().clone()}


def load_branch_checkpoint(path, ctx, *, branch):
    value = torch.load(path, map_location='cpu', weights_only=True)
    require(value['schema'] == CHECKPOINT_SCHEMA and value['step'] == 4000
            and value['starting_step'] == 2000 and value['additional_updates_completed'] == 2000,
            'Unexpected completed continuation checkpoint')
    require(value['branch'] == branch and value['learning_rate'] == BRANCHES[branch]
            and value['experiment'] == ctx.experiment and value['bindings'] == ctx.bindings
            and value['tensor_bindings'] == ctx.tensor_bindings and value['sample_ids'] == ctx.sample_ids
            and value['model_spec'] == ctx.reference.model.MODEL_SPEC,
            'Continuation checkpoint detached from its declared experiment')
    return value
