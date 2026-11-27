"""Frozen CPU evaluation of actual Step69/70 checkpoints on Step67 images.

This evaluates twenty fit images and forty unused frame observations from the
same source family. It makes no optimizer update, fits no calibration/readout,
and does not rerun or weaken the original same-device CUDA verifier.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
from zipfile import ZipFile

SOURCE_MANIFEST_SHA = 'cb8ca9b9f15f43781566bb7b4d07a5491579403c7da87b1b7a9f9f6978c5799a'
CHECKPOINTS = {
    'baseline': ('reference/results/final.pt', '0ecf0369e3bc306a5c9af042c2695319490050633d4c70a72c1886e308ba1b76', 2000),
    'control': ('results/control/final.pt', 'bd80382256ab4cff76c0068c1d05a17b7469b4baf1ef202c13afc52601ba569c', 4000),
    'lower_lr': ('results/lower_lr/final.pt', '2b7a06bbcf99a203a4cc5b8350c096281c511b7396b52529e73084dbf55db5c2', 4000),
}
HANDS = ('left_wrist', 'left_palm', 'left_fingertip', 'right_wrist', 'right_palm', 'right_fingertip')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def summarize(predicted, dataset, indices, ref_data):
    import numpy as np
    rows = [dataset['rows'][i] for i in indices]
    target = dataset['targets_xy'][indices]
    xy = predicted[indices]
    error = np.linalg.norm(xy - target, axis=-1)

    def stats(values):
        values = np.asarray(values, dtype=np.float64)
        require(values.size > 0 and np.isfinite(values).all(), 'Invalid distance group')
        return {'joint_observations': int(values.size),
                'mean_error_px': float(values.mean()), 'median_error_px': float(np.median(values)),
                'p95_error_px': float(np.quantile(values, .95, method='linear')),
                'max_error_px': float(values.max()),
                'mean_squared_euclidean_error_px2': float(np.mean(values * values)),
                'above_8px_count': int(np.count_nonzero(values > 8.0))}

    moving = np.asarray([row['camera_id'] == 'camera_sweep_001' for row in rows])
    hands = [dataset['joint_names'].index(name) for name in HANDS]
    groups = {'fixed': stats(error[~moving]), 'moving': stats(error[moving]),
              'distal_hands': stats(error[:, hands])}
    response = {}
    for camera in sorted({row['camera_id'] for row in rows}):
        selected = [i for i, row in enumerate(rows) if row['camera_id'] == camera]
        a, b = target[selected], xy[selected]
        a, b = a - a.mean(axis=0, keepdims=True), b - b.mean(axis=0, keepdims=True)
        energy_a, energy_b = float(np.sum(a * a)), float(np.sum(b * b))
        response[camera] = {'sample_count': len(selected),
                            'response_gain': float(np.sum(a * b)) / energy_a if energy_a else None,
                            'target_centered_energy_px2': energy_a,
                            'predicted_centered_energy_px2': energy_b,
                            'centered_residual_sse_px2': float(np.sum((b - a) ** 2)),
                            'target_variation_rms_px': float(np.sqrt(np.mean(np.sum(a * a, axis=-1)))),
                            'predicted_variation_rms_px': float(np.sqrt(np.mean(np.sum(b * b, axis=-1))))}
    wi, wj = np.unravel_index(int(np.argmax(error)), error.shape)
    return {'sample_count': len(indices),
            'fit_metrics': ref_data.calculate_metrics(xy, target, dataset['joint_names'], rows),
            'grouped_metrics': groups, 'within_camera_response': response,
            'above_8px_count': int(np.count_nonzero(error > 8.0)),
            'worst_observation': {'sample_id': rows[wi]['sample_id'], 'case': rows[wi]['case'],
                                  'source_frame': rows[wi]['source_frame'], 'camera_id': rows[wi]['camera_id'],
                                  'joint_name': dataset['joint_names'][wj], 'error_px': float(error[wi, wj])}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--step70-run', type=Path, required=True)
    parser.add_argument('--step67-archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root, output = args.step70_run.resolve(), args.output.resolve()
    require(not output.exists(), 'Choose a new output directory; existing evidence is preserved')
    require(not output.is_relative_to(root), 'Evaluation output must be outside the immutable source run')
    require(sha(root / 'SHA256SUMS.json') == SOURCE_MANIFEST_SHA, 'Unexpected issued Step70 manifest')
    for name, (relative, expected, step) in CHECKPOINTS.items():
        require(sha(root / relative) == expected, 'Checkpoint differs from the actual returned run: ' + name)
    sys.path.insert(0, str(root))
    import bundle_io
    immutable_before = bundle_io.package_check(root)
    import numpy as np
    import torch
    from dm70_learning import prepare, state_digest, tensor_record
    from dm71_dataset import load_dataset

    started = time.perf_counter()
    ctx = prepare(root, 'control', 'cpu')
    ref = ctx.reference
    dataset = load_dataset(args.step67_archive, ref.root / 'input')
    fit, unused = dataset['fit_indices'], dataset['unused_indices']
    require(len(dataset['rows']) == 60 and len(fit) == 20 and len(unused) == 40,
            'Unexpected all-image inventory')
    require([dataset['rows'][i]['sample_id'] for i in fit] == ctx.sample_ids,
            'The original fit observation ordering changed')
    require(np.array_equal(dataset['images'][fit], ctx.data['images']) and
            np.array_equal(dataset['targets_xy'][fit], ctx.data['targets_xy']),
            'Fit image decoding or targets differ from the original implementation')
    images = torch.from_numpy(np.ascontiguousarray(dataset['images'])).permute(0, 3, 1, 2).contiguous().to(
        device=ctx.device, dtype=torch.float32)
    images.div_(255.0)
    require(torch.equal(images[fit], ctx.images), 'Fit normalized RGB differs from the original CPU implementation')
    unused_unique = []
    representatives = {}
    for i in unused:
        key = hashlib.sha256(dataset['images'][i].tobytes()).hexdigest()
        if key in representatives:
            first = representatives[key]
            require(np.array_equal(dataset['targets_xy'][i], dataset['targets_xy'][first]),
                    'Identical resized RGB has different supervision; inspect the ambiguity')
        else:
            representatives[key] = i
            unused_unique.append(i)
    require(len(unused_unique) == 35, 'Expected duplicate inventory changed')
    output.mkdir(parents=True, exist_ok=False)
    with ZipFile(args.step67_archive) as archive:
        for row in dataset['rows']:
            row['image_path'] = f"images/{row['case']}/{row['camera_id']}_{row['source_frame']:06d}.png"
            raw = archive.read(row['original_image_path'])
            destination = output / row['image_path']
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open('xb') as stream:
                stream.write(raw)
            row['review_image_sha256'] = hashlib.sha256(raw).hexdigest()
    groups = {'fit': fit, 'unused': unused, 'unused_unique_rgb': unused_unique}
    predictions = {'schema': 'dancemotion.step71.frozen_cpu_predictions.v1',
                   'coordinate_system': 'continuous_top_left_image_edge_xy; pixel(i,j)_center=(i+0.5,j+0.5)',
                   'normalization_width_px': 1280, 'joint_names': dataset['joint_names'], 'models': {}}
    models = {}
    measured_xy = {}
    verification = ref.data.read_json(root / 'results/verification.json')
    original_states = {}
    for name, (relative, expected, step) in CHECKPOINTS.items():
        checkpoint = torch.load(root / relative, map_location='cpu', weights_only=True)
        require(checkpoint['step'] == step and checkpoint['model_spec'] == ref.model.MODEL_SPEC,
                'Foreign checkpoint step or model specification')
        if name == 'baseline':
            require(checkpoint['schema'] == ref.train.CHECKPOINT_SCHEMA, 'Foreign baseline schema')
            native = verification['baseline']
            saved = ref.data.read_json(root / 'reference/results/predictions.json')
        else:
            require(checkpoint['schema'] == 'dancemotion.step70.continuation_checkpoint.v1' and
                    checkpoint['branch'] == name and checkpoint['bindings'] == ctx.bindings,
                    'Foreign continuation checkpoint or source binding')
            native = verification['branches'][name]
            saved = ref.data.read_json(root / f'results/{name}/predictions.json')
        require(native['fit_goal_met'] is False, 'Original fit outcome changed')
        require([row['sample_id'] for row in saved['rows']] == ctx.sample_ids, 'Saved predictions reordered')
        saved_xy = np.asarray([row['pixel_xy'] for row in saved['rows']], dtype=np.float64)
        model = ref.model.build_model().to(ctx.device)
        model.load_state_dict(checkpoint['model_state'], strict=True)
        model_readback = ref.train.compare_tree(checkpoint['model_state'], model.state_dict(), atol=0.0, rtol=0.0)
        optimizer = ref.train.optimizer_for(model)
        optimizer.load_state_dict(copy.deepcopy(checkpoint['optimizer_state']))
        adam_readback = ref.train.compare_tree(checkpoint['optimizer_state'], optimizer.state_dict(), atol=0.0, rtol=0.0)
        require(all(float(value['step']) == step for value in optimizer.state_dict()['state'].values()),
                'Actual Adam counters differ from the saved update')
        before_state = state_digest({'model': model.state_dict(), 'optimizer': optimizer.state_dict()})
        before_source_memory = state_digest(checkpoint)
        normalized = torch.empty((60, 32, 2), dtype=torch.float32)
        inference_started = time.perf_counter()
        batches = [fit, unused[:20], unused[20:]]
        for indices in batches:
            normalized[indices] = ref.train.predict_normalized(model, images[indices])
        inference_seconds = time.perf_counter() - inference_started
        require(torch.isfinite(normalized).all().item(), 'Nonfinite frozen inference')
        xy = normalized.to(torch.float64).numpy() * 1280.0
        measured_xy[name] = xy
        gap = xy[fit] - saved_xy
        summaries = {group: summarize(xy, dataset, indices, ref.data) for group, indices in groups.items()}
        fit_metrics = summaries['fit']['fit_metrics']
        fit_goal = bool(fit_metrics['mean_error_px'] <= 2.0 and fit_metrics['max_error_px'] <= 8.0)
        require(fit_goal == native['fit_goal_met'], 'Observed CPU inference changes the original fit outcome')
        require(before_state == state_digest({'model': model.state_dict(), 'optimizer': optimizer.state_dict()})
                and before_source_memory == state_digest(checkpoint), 'Frozen evaluation mutated numerical state')
        predictions['models'][name] = {'checkpoint_sha256': expected, 'source_step': step,
                                      'rows': [{'sample_id': row['sample_id'], 'pixel_xy': points}
                                               for row, points in zip(dataset['rows'], xy.tolist())]}
        models[name] = {'checkpoint_relative_path': relative, 'checkpoint_sha256': expected,
                        'source_step': step, 'native_fit_goal_met': native['fit_goal_met'],
                        'native_fit_metrics': native['fit_metrics'], 'cpu_fit_goal_met': fit_goal,
                        'subsets': summaries, 'model_state_readback': model_readback,
                        'adam_state_readback': adam_readback,
                        'frozen_numerical_state_sha256': before_state,
                        'model_and_adam_state_unchanged': True, 'source_checkpoint_memory_unchanged': True,
                        'optimizer_updates': 0, 'inference_seconds_for_sixty_images': inference_seconds,
                        'cross_device_readback': {
                            'maximum_absolute_coordinate_difference_px': float(np.max(np.abs(gap))),
                            'maximum_joint_euclidean_difference_px': float(np.linalg.norm(gap, axis=-1).max()),
                            'mean_joint_euclidean_difference_px': float(np.linalg.norm(gap, axis=-1).mean()),
                            'original_runtime': checkpoint['runtime'], 'cpu_runtime': ctx.runtime,
                            'original_saved_predictions_used_as_unused_predictions': False,
                            'scope': 'Observed CPU inference relative to saved CUDA fit predictions. This is not a same-environment verifier replay.'}}
        original_states[name] = {'checkpoint_sha256': expected, 'frozen_numerical_state_sha256': before_state}
        print('STEP71_FROZEN_CPU_EVALUATED ' + name + ' ' + json.dumps({
            group: {'mean_px': summaries[group]['fit_metrics']['mean_error_px'],
                    'max_px': summaries[group]['fit_metrics']['max_error_px'],
                    'above_8px': summaries[group]['above_8px_count']} for group in groups}), flush=True)
        del checkpoint, model, optimizer

    comparisons = {}
    for name in ('control', 'lower_lr'):
        comparisons[name] = {}
        for group, indices in groups.items():
            baseline_error = np.linalg.norm(measured_xy['baseline'][indices] - dataset['targets_xy'][indices], axis=-1)
            condition_error = np.linalg.norm(measured_xy[name][indices] - dataset['targets_xy'][indices], axis=-1)
            change = condition_error - baseline_error
            comparisons[name][group] = {'improved_joint_observations': int(np.count_nonzero(change < 0)),
                                        'worsened_joint_observations': int(np.count_nonzero(change > 0)),
                                        'equal_joint_observations': int(np.count_nonzero(change == 0)),
                                        'mean_error_change_px': float(condition_error.mean() - baseline_error.mean()),
                                        'maximum_error_change_px': float(condition_error.max() - baseline_error.max())}
    require(bundle_io.package_check(root) == immutable_before, 'Immutable source package changed during evaluation')
    for name, (relative, expected, step) in CHECKPOINTS.items():
        require(sha(root / relative) == expected, 'A source checkpoint file changed')
    report = {'schema': 'dancemotion.step71.frozen_cpu_frame_diagnostic.v1',
              'status': 'FROZEN_CHECKPOINT_CPU_FRAME_DIAGNOSTIC_COMPLETE',
              'optimizer_updates': 0, 'models': models, 'comparisons_to_baseline': comparisons,
              'sample_count': 60, 'fit_sample_count': 20, 'unused_sample_count': 40,
              'unused_unique_rgb_count': 35, 'source_family_count': 1,
              'split_assignment': 'unassigned', 'independent_generalization_test': False,
              'source_training_approval_changed': False, 'original_step69_fit_goal_met': False,
              'original_step70_fit_goal_met': {'control': False, 'lower_lr': False},
              'source_step70_package_manifest_sha256': SOURCE_MANIFEST_SHA,
              'step67_archive_sha256': sha(args.step67_archive),
              'runtime': ctx.runtime, 'dataset_provenance': dataset['provenance'],
              'normalized_sixty_image_tensor': tensor_record(images),
              'fit_decoded_rgb_targets_and_normalized_tensor_match_original_cpu_loader_exactly': True,
              'cpu_fit_tensor_bindings': ctx.tensor_bindings,
              'source_cuda_fit_tensor_bindings': verification['tensor_bindings'],
              'cpu_and_cuda_fit_tensor_bindings_equal': ctx.tensor_bindings == verification['tensor_bindings'],
              'fixed_batch_size': 20, 'batch_count_per_model': 3,
              'group_indices': groups, 'all_original_files_and_numerical_states_unchanged': True,
              'same_device_cuda_verifier_called_or_modified': False,
              'checkpoint_selected_or_promoted': False,
              'duplicate_sensitivity_scope': 'All forty unused records remain the primary diagnostic. The thirty-five unique resized-RGB representatives have identical targets within every duplicate group and form a separately labelled sensitivity summary.',
              'evaluation_scope': 'Frozen image-only inference on the original twenty fit images and forty unused Step67 frame observations from the same related source family. Related poses, common camera rigs, and duplicate frame-one images limit interpretation; this is not an independent benchmark.',
              'elapsed_seconds': time.perf_counter() - started,
              'implementation_sha256': {Path(__file__).name: sha(Path(__file__)),
                                        'dm71_dataset.py': sha(Path(__file__).parent / 'dm71_dataset.py')},
              'source_checkpoints': original_states}
    dataset_record = {'schema': 'dancemotion.step71.review_dataset.v1', 'rows': dataset['rows'],
                      'targets_xy': dataset['targets_xy'].tolist(), 'joint_names': dataset['joint_names'],
                      'skeleton_edges': dataset['skeleton_edges'], 'fit_indices': fit, 'unused_indices': unused,
                      'provenance': dataset['provenance']}
    write(output / 'dataset.json', dataset_record)
    write(output / 'predictions.json', predictions)
    write(output / 'report.json', report)
    write(output / 'input_provenance.json', dataset['provenance'])
    for name in ('dm71_evaluate.py', 'dm71_dataset.py'):
        shutil.copyfile(Path(__file__).parent / name, output / name)
    print('FROZEN_CHECKPOINT_CPU_FRAME_DIAGNOSTIC_COMPLETE ' + str(output), flush=True)


if __name__ == '__main__':
    main()
