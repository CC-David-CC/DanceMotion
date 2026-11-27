"""Read the final checkpoint in a fresh process and measure the actual fit.

This repeats inference with the same model implementation. It is a checkpoint
readback, not an independent model algorithm or a held-out evaluation.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from dm69_data import read_json, calculate_metrics, baselines, require
from dm69_model import MODEL_SPEC, build_model
from dm69_train import (setup_runtime, load_tensors, load_checkpoint, input_bindings,
                        implementation_bindings, predict_normalized, compare_tree,
                        compare_environment, optimizer_for, sync, memory_record,
                        write_json, sha256)


def read_predictions(path, sample_ids, step):
    value = read_json(path)
    require(value['schema'] == 'dancemotion.step69.predictions.v1'
            and value['step'] == step and value['normalization_width_px'] == 1280,
            'Unexpected prediction record')
    require([r['sample_id'] for r in value['rows']] == sample_ids,
            'Prediction row association changed')
    xy = np.asarray([r['pixel_xy'] for r in value['rows']], dtype=np.float64)
    require(xy.shape == (20, 32, 2) and np.isfinite(xy).all(), 'Invalid complete predictions')
    return xy


def verify(input_root, output, device_name):
    start = time.perf_counter()
    require(not (output / 'verification.json').exists(), 'Verification already exists')
    bindings, code = input_bindings(input_root), implementation_bindings()
    first = read_json(output / 'first_report.json')
    resumed = read_json(output / 'resume_report.json')
    recovery = read_json(output / 'resume_check.json')
    require(first['status'] == 'STEP69_FIRST_PHASE_COMPLETE'
            and resumed['status'] == 'STEP69_RESUMED_PHASE_COMPLETE'
            and recovery['status'] == 'STEP69_CHECKPOINT_RESUME_VERIFIED',
            'Both real training phases and the recovery comparison must finish first')
    require(first['actual_optimizer_updates'] == 1001 and resumed['actual_optimizer_updates'] == 1000
            and first['trajectory_updates'] == resumed['trajectory_updates'] == 1000,
            'Fixed update budget changed')
    update_check = first['first_update_checks']
    require(update_check['finite_nonzero_gradient'] is True
            and math.isfinite(update_check['gradient_l2_norm']) and update_check['gradient_l2_norm'] > 0
            and bool(update_check['changed_parameter_tensors']), 'No recorded finite learning update')
    require(recovery['midpoint_sha256'] == sha256(output / 'midpoint.pt')
            and recovery['reference_next_sha256'] == sha256(output / 'reference_next.pt')
            and resumed['resume_check_sha256'] == sha256(output / 'resume_check.json'),
            'Recovery record detached from actual checkpoints')
    for record in (first, resumed, recovery):
        require(record['input_bindings'] == bindings and record['implementation_sha256'] == code,
                'A training phase used different bytes')
    device, runtime = setup_runtime(device_name)
    data, images, target_tensor = load_tensors(input_root, device)
    ids = [r['sample_id'] for r in data['rows']]
    final_path = output / 'final.pt'
    checkpoint = load_checkpoint(final_path, bindings=bindings, code=code, sample_ids=ids, step=2000)
    require(resumed['checkpoints'] == [{'path': 'final.pt', 'sha256': sha256(final_path),
                                      'bytes': final_path.stat().st_size, 'step': 2000}],
            'Final phase receipt detached from checkpoint bytes')
    compare_environment(checkpoint['runtime'], runtime)
    model = build_model().to(device)
    model.load_state_dict(checkpoint['model_state'], strict=True)
    optimizer = optimizer_for(model)
    optimizer.load_state_dict(checkpoint['optimizer_state'])
    state_checks = {'model': compare_tree(checkpoint['model_state'], model.state_dict()),
                    'optimizer': compare_tree(checkpoint['optimizer_state'], optimizer.state_dict())}
    states = optimizer.state_dict()['state']
    require(len(states) == len(list(model.parameters())) and all(
        float(s['step'].detach().cpu().item()) == 2000.0 for s in states.values()),
        'Final optimizer did not retain update 2000 for every parameter')
    sync(device)
    inference_start = time.perf_counter()
    prediction_norm = predict_normalized(model, images)
    sync(device)
    inference_seconds = time.perf_counter() - inference_start
    state_checks['prediction'] = compare_tree(checkpoint['prediction_normalized'], prediction_norm)
    predicted_xy = prediction_norm.to(torch.float64).numpy() * 1280.0
    recorded_xy = read_predictions(output / 'predictions.json', ids, 2000)
    record_gap = float(np.max(np.abs(predicted_xy - recorded_xy)))
    require(record_gap <= 0.002, 'Fresh inference differs from the saved prediction pixels')
    # With no stochastic or batch-dependent layers, reversing the input batch
    # must reverse the predictions. No target metadata is an argument to forward.
    reversed_prediction = predict_normalized(model, torch.flip(images, dims=[0])).flip(0)
    permutation_check = compare_tree(prediction_norm, reversed_prediction)
    blank_prediction = predict_normalized(model, torch.zeros_like(images))
    blank_xy = blank_prediction.to(torch.float64).numpy() * 1280.0
    blank_spread = float(np.max(np.abs(blank_xy - blank_xy[0:1])))
    require(blank_spread <= 0.002, 'Identical input pixels produced sample-dependent outputs')
    names, rows = data['experiment']['joint_names'], data['rows']
    truth = data['targets_xy']
    metrics = calculate_metrics(predicted_xy, truth, names, rows)
    initial = calculate_metrics(read_predictions(output / 'initial_predictions.json', ids, 0), truth, names, rows)
    refs = baselines(data)
    controls = {
        'batch_reversal': permutation_check,
        'identical_blank_images_max_prediction_spread_px': blank_spread,
        'blank_image_metrics': calculate_metrics(blank_xy, truth, names, rows),
        'reassigned_predictions_metrics': calculate_metrics(np.roll(predicted_xy, 1, axis=0), truth, names, rows),
        'scope': 'Same fit images only. Input response is not evidence of pose semantics or generalization.',
    }
    criteria = data['experiment']['fit_criteria']
    goal = metrics['mean_error_px'] <= criteria['mean_error_px_at_most'] and metrics['max_error_px'] <= criteria['max_error_px_at_most']
    require(input_bindings(input_root) == bindings and implementation_bindings() == code,
            'Input or implementation bytes changed during verification')
    record = {
        'schema': 'dancemotion.step69.final_checkpoint_verification.v1',
        'status': 'STEP69_FINAL_CHECKPOINT_VERIFIED',
        'purpose': 'pipeline_overfit_diagnostic', 'fit_goal_met': bool(goal),
        'fit_criteria': criteria, 'fit_metrics': metrics, 'initial_fit_metrics': initial,
        'baselines': refs, 'input_response_controls': controls,
        'sample_count': 20, 'joint_observations': 640, 'world_samples': 4, 'source_episodes': 2,
        'source_dataset_status': data['experiment']['source_dataset_status'],
        'runtime': runtime, 'model_spec': MODEL_SPEC,
        'parameter_count': sum(p.numel() for p in model.parameters()),
        'trajectory_updates': 2000, 'extra_recovery_control_updates': 1,
        'actual_optimizer_updates_across_workers': 2001,
        'final_checkpoint_sha256': sha256(final_path),
        'final_prediction_json_sha256': sha256(output / 'predictions.json'),
        'checkpoint_readback': state_checks, 'maximum_saved_prediction_difference_px': record_gap,
        'input_bindings': bindings, 'implementation_sha256': code,
        'fresh_process_inference_seconds_for_twenty_images': inference_seconds,
        'memory': memory_record(device), 'elapsed_seconds': time.perf_counter() - start,
        'evaluation_scope': 'Resubstitution on the exact twenty images used by the optimizer.',
        'independent_evaluation_performed': False,
        'source_promoted_to_training_dataset': False,
        'visibility_used_as_joint_mask': False,
        'limitations': [
            'A positive fit result checks this implementation and these images; it does not establish generalization.',
            'Background, camera, lighting, and pose are correlated in this tiny set.',
            'Geometric projected joint centers are complete targets even when direct image evidence is ambiguous.',
            'Source visual observations remain separate and are not inferred from optimizer execution.',
            'Checkpoint readback uses the same architecture and decoder in a new process.',
        ],
    }
    write_json(output / 'verification.json', record)
    print('STEP69_FINAL_CHECKPOINT_VERIFIED', flush=True)
    print('STEP69_FIT_GOAL_MET' if goal else 'STEP69_FIT_GOAL_NOT_MET', flush=True)
    print(f"STEP69_FIT_RESULT mean_px={metrics['mean_error_px']:.6f} max_px={metrics['max_error_px']:.6f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--device', required=True, choices=('cpu', 'cuda:0'))
    args = parser.parse_args()
    try:
        verify(args.input.resolve(), args.output.resolve(), args.device)
    except BaseException as exc:
        failure = args.output / 'verification_failure.json'
        if args.output.is_dir() and not failure.exists():
            try:
                write_json(failure, {'schema': 'dancemotion.step69.verification_failure.v1',
                                    'success': False, 'exception_type': type(exc).__name__,
                                    'message': str(exc), 'traceback': traceback.format_exc()})
            except Exception as saving:
                print('STEP69_VERIFICATION_FAILURE_RECORD_UNAVAILABLE', str(saving), flush=True)
        raise


if __name__ == '__main__':
    main()
