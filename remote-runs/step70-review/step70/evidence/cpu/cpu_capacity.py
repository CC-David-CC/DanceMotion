"""One CPU readback and affine-readout capacity diagnostic of actual Step69.

This is a new diagnostic on the returned fixed-budget checkpoint, not a rerun
of Step69's same-device verifier and not a replacement fit result. The original
model, optimizer, source data and failed fit-goal record remain untouched.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import time


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    project, output = args.project.resolve(), args.output.resolve()
    assert project.is_dir() and not output.exists()
    output.mkdir(parents=True)
    started = time.perf_counter()
    sys.path.insert(0, str(project))
    import numpy as np
    import PIL
    import torch
    from dm69_data import read_json, calculate_metrics
    from dm69_model import MODEL_SPEC, build_model
    from dm69_train import (setup_runtime, load_tensors, load_checkpoint,
                            input_bindings, implementation_bindings,
                            predict_normalized)

    assert str(torch.__version__) == '2.14.1+cpu', str(torch.__version__)
    assert np.__version__ == '2.5.4', np.__version__
    assert PIL.__version__ == '13.0.0', PIL.__version__
    print('STEP70_CPU_DIAGNOSTIC_ENVIRONMENT', str(torch.__version__), np.__version__, PIL.__version__, flush=True)
    checkpoint_path = project / 'results/final.pt'
    checkpoint_sha_before = digest(checkpoint_path)
    bindings = input_bindings(project / 'input')
    implementation = implementation_bindings()
    returned = read_json(project / 'results/verification.json')
    assert returned['status'] == 'STEP69_FINAL_CHECKPOINT_VERIFIED'
    assert returned['fit_goal_met'] is False
    assert returned['final_checkpoint_sha256'] == checkpoint_sha_before
    device, runtime = setup_runtime('cpu')
    assert str(device) == 'cpu' and torch.get_num_threads() == 2
    data, images, normalized_targets = load_tensors(project / 'input', device)
    sample_ids = [row['sample_id'] for row in data['rows']]
    checkpoint = load_checkpoint(checkpoint_path, bindings=bindings,
                                 code=implementation, sample_ids=sample_ids, step=2000)
    # load_checkpoint calls torch.load(..., map_location='cpu', weights_only=True).
    # Deliberately do not call compare_environment: this is a cross-device study.
    base = build_model().to(device)
    base.load_state_dict(checkpoint['model_state'], strict=True)
    base.eval()
    inference_started = time.perf_counter()
    cpu_prediction_normalized = predict_normalized(base, images)
    original_inference_seconds = time.perf_counter() - inference_started
    cpu_xy = cpu_prediction_normalized.to(torch.float64).numpy() * 1280.0
    gpu_record = read_json(project / 'results/predictions.json')
    assert gpu_record['schema'] == 'dancemotion.step69.predictions.v1'
    assert gpu_record['step'] == 2000 and gpu_record['normalization_width_px'] == 1280
    assert [row['sample_id'] for row in gpu_record['rows']] == sample_ids
    gpu_xy = np.asarray([row['pixel_xy'] for row in gpu_record['rows']], dtype=np.float64)
    assert gpu_xy.shape == cpu_xy.shape == (20, 32, 2)
    assert np.isfinite(cpu_xy).all() and np.isfinite(gpu_xy).all()
    pixel_gap = cpu_xy - gpu_xy
    gap_norm = np.linalg.norm(pixel_gap, axis=-1)
    truth = data['targets_xy']
    names, rows = data['experiment']['joint_names'], data['rows']
    base_metrics = calculate_metrics(cpu_xy, truth, names, rows)
    baseline_target = truth.reshape(20, 64) / 1280.0
    print('STEP70_ORIGINAL_CPU_READBACK', 'mean_px=' + str(base_metrics['mean_error_px']),
          'max_px=' + str(base_metrics['max_error_px']), flush=True)

    assert isinstance(base.head[3], torch.nn.Linear)
    assert (base.head[3].in_features, base.head[3].out_features) == (128, 64)
    with torch.no_grad():
        latent = base.head[:3](base.features(images)).detach().cpu()
        direct_original = base.head[3](latent).reshape(20, 32, 2)
    assert latent.dtype == torch.float32 and tuple(latent.shape) == (20, 128)
    assert torch.equal(direct_original, cpu_prediction_normalized)
    features = latent.to(torch.float64).numpy()
    affine = np.column_stack((features, np.ones(20, dtype=np.float64)))
    feature_singular = np.linalg.svd(features, compute_uv=False)
    # Exactly one solve; no cutoff/regularization sweep and no iterative fitting.
    solution, residuals, rank, singular = np.linalg.lstsq(affine, baseline_target, rcond=None)
    assert solution.shape == (129, 64) and singular.shape == (20,)
    assert np.isfinite(solution).all() and np.isfinite(singular).all()
    fitted64_norm = affine @ solution
    fitted64_xy = fitted64_norm.reshape(20, 32, 2) * 1280.0
    fit64_metrics = calculate_metrics(fitted64_xy, truth, names, rows)

    # Test the actual float32 hypothesis space and accumulation, not just the
    # ideal float64 matrix equation. Only an in-memory clone's last affine layer
    # is replaced. Its old Adam state is never reused with this fitted readout.
    candidate = copy.deepcopy(base)
    candidate.eval()
    weight = np.ascontiguousarray(solution[:-1].T, dtype=np.float32)
    bias = np.ascontiguousarray(solution[-1], dtype=np.float32)
    with torch.no_grad():
        candidate.head[3].weight.copy_(torch.from_numpy(weight))
        candidate.head[3].bias.copy_(torch.from_numpy(bias))
    changed = [name for name, value in base.state_dict().items()
               if not torch.equal(value, candidate.state_dict()[name])]
    assert set(changed) <= {'head.3.weight', 'head.3.bias'} and changed
    candidate_norm = predict_normalized(candidate, images)
    candidate_xy = candidate_norm.to(torch.float64).numpy() * 1280.0
    fit32_metrics = calculate_metrics(candidate_xy, truth, names, rows)
    print('STEP70_AFFINE_READOUT_DIAGNOSTIC', 'rank=' + str(rank),
          'fp64_max_px=' + str(fit64_metrics['max_error_px']),
          'fp32_max_px=' + str(fit32_metrics['max_error_px']), flush=True)

    original_weight = base.head[3].weight.detach().cpu().to(torch.float64).numpy()
    original_bias = base.head[3].bias.detach().cpu().to(torch.float64).numpy()
    original_affine_norm = float(np.linalg.norm(np.vstack((original_weight.T, original_bias))))
    solved_affine_norm = float(np.linalg.norm(solution))
    distances = []
    for i in range(20):
        for j in range(i + 1, 20):
            distance = float(np.linalg.norm(features[i] - features[j]))
            scale = float((np.linalg.norm(features[i]) + np.linalg.norm(features[j])) / 2.0)
            distances.append({'i': i, 'j': j, 'same_camera': rows[i]['camera_id'] == rows[j]['camera_id'],
                              'feature_l2_distance': distance,
                              'relative_to_mean_feature_norm': distance / scale if scale else None})
    within = [d['feature_l2_distance'] for d in distances if d['same_camera']]
    between = [d['feature_l2_distance'] for d in distances if not d['same_camera']]
    min_pair = min(distances, key=lambda item: item['feature_l2_distance'])
    float32_feature_epsilon = float(np.finfo(np.float32).eps)
    inferred_rcond = float(np.finfo(np.float64).eps * max(affine.shape))
    retained_condition = float(singular[0] / singular[int(rank) - 1]) if rank else None

    write_json(output / 'predictions.json', {
        'schema': 'dancemotion.step70.cpu_capacity_predictions.v1',
        'purpose': 'diagnostic_readout_capacity_only',
        'source_step69_fit_goal_met': False,
        'normalization_width_px': 1280,
        'rows': [{'sample_id': sid, 'original_cpu_pixel_xy': a.tolist(),
                  'original_gpu_pixel_xy': g.tolist(), 'affine_float64_pixel_xy': b.tolist(),
                  'affine_float32_clone_pixel_xy': c.tolist()}
                 for sid, a, g, b, c in zip(sample_ids, cpu_xy, gpu_xy, fitted64_xy, candidate_xy)],
    })
    with (output / 'diagnostic_affine_readout.npz').open('xb') as stream:
        np.savez(stream, solution_float64=solution, weight_float32=weight, bias_float32=bias,
                 features_float32=latent.numpy(), target_native_pixel_xy=truth)

    assert digest(checkpoint_path) == checkpoint_sha_before
    assert input_bindings(project / 'input') == bindings
    assert implementation_bindings() == implementation
    report = {
        'schema': 'dancemotion.step70.cpu_capacity_diagnostic.v1',
        'status': 'ACTUAL_STEP69_CPU_READBACK_AND_AFFINE_CAPACITY_MEASURED',
        'source_checkpoint_sha256': checkpoint_sha_before,
        'source_step69_fit_goal_met': False,
        'original_fit_criteria': returned['fit_criteria'],
        'cpu_runtime': runtime, 'original_checkpoint_runtime': checkpoint['runtime'],
        'same_device_verifier_called_or_modified': False,
        'cross_device_comparison': {
            'maximum_absolute_coordinate_difference_px': float(np.max(np.abs(pixel_gap))),
            'maximum_joint_euclidean_difference_px': float(gap_norm.max()),
            'mean_joint_euclidean_difference_px': float(gap_norm.mean()),
            'scope': 'Actual CPU versus saved GPU predictions, with matching Torch release/NumPy/Pillow but different device and Python patch version. No bitwise or same-environment claim.',
        },
        'original_cpu_metrics': base_metrics,
        'affine_float64_equation_metrics': fit64_metrics,
        'affine_float32_clone_inference_metrics': fit32_metrics,
        'features': {
            'shape': [20, 128], 'dtype_when_computed': 'torch.float32',
            'exact_unique_rows': int(np.unique(latent.numpy(), axis=0).shape[0]),
            'raw_feature_singular_values': feature_singular.tolist(),
            'augmented_affine_shape': list(affine.shape),
            'augmented_affine_singular_values': singular.tolist(),
            'lstsq_rank': int(rank), 'rcond_argument': None,
            'numpy_default_rcond_epsilon_times_max_dimension': inferred_rcond,
            'retained_singular_value_condition_number': retained_condition,
            'condition_number_times_float32_epsilon': retained_condition * float32_feature_epsilon if retained_condition else None,
            'within_camera_pair_distance_range': [min(within), max(within)],
            'between_camera_pair_distance_range': [min(between), max(between)],
            'minimum_distance_pair': {**min_pair, 'sample_ids': [sample_ids[min_pair['i']], sample_ids[min_pair['j']]]},
            'residuals_returned_by_numpy_lstsq': residuals.tolist(),
        },
        'readout': {
            'original_affine_l2_norm': original_affine_norm,
            'float64_solution_l2_norm': solved_affine_norm,
            'solution_to_original_l2_norm_ratio': solved_affine_norm / original_affine_norm,
            'original_max_absolute_weight': float(np.max(np.abs(original_weight))),
            'solution_max_absolute_coefficient': float(np.max(np.abs(solution))),
            'clone_modified_parameter_names': changed,
            'cloned_final_layer_parameter_count': 128 * 64 + 64,
            'total_model_parameter_count': MODEL_SPEC['parameter_count'],
            'optimizer_created_or_updated': False,
            'old_adam_state_applied_to_modified_head': False,
            'cutoff_or_regularization_sweep': False,
            'least_squares_solves': 1,
            'float64_to_float32_clone_maximum_coordinate_gap_px': float(np.max(np.abs(candidate_xy - fitted64_xy))),
        },
        'input_bindings': bindings, 'implementation_sha256': implementation,
        'original_checkpoint_and_inputs_unchanged': True,
        'source_dataset_status': data['experiment']['source_dataset_status'],
        'original_cpu_inference_seconds': original_inference_seconds,
        'elapsed_seconds': time.perf_counter() - started,
        'script_sha256': digest(Path(__file__)),
        'outputs_sha256': {p.name: digest(p) for p in sorted(output.iterdir()) if p.is_file()},
        'limitations': [
            'All twenty images and all labels are reused; no unseen-image, unseen-motion, or real-camera performance was tested.',
            'An affine solve with more coefficients than sample rows can interpolate distinctions unrelated to anatomical pose.',
            'A large readout norm or poor singular-value conditioning can amplify tiny feature changes.',
            'This diagnostic does not identify why end-to-end Adam failed the Step69 maximum-error target.',
            'The modified readout is an in-memory diagnostic clone, not a promoted training checkpoint or replacement for Step69.',
        ],
    }
    write_json(output / 'report.json', report)
    print(json.dumps({k: report[k] for k in ('status', 'cross_device_comparison', 'features', 'readout', 'elapsed_seconds')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
