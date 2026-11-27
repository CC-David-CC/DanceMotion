"""Run one frozen Step72 coverage condition in a fresh CPU or CUDA process."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import traceback

from dm72_learning import (BRANCHES, prepare, predict_batched, native_xy, distance_stats,
                           measurements, prediction_record, checkpoint_record,
                           current_bindings, input_tensor_bindings, require, sha,
                           write_json, read_json)

import numpy as np
import torch


def run_iterations(ctx, updates, *, on_progress=None):
    """One numerical loop; the production CLI always requests all2,000 updates.

Release checks can call this helper for a few actual CPU updates. The resulting
Adam counters and ctx.completed_updates remain their true values; they cannot
be passed off as a completed production checkpoint.
    """
    require(type(updates) is int and 0 < updates <= 2000 - ctx.completed_updates,
            'Invalid remaining numerical update count')
    require(sha(ctx.root / 'results/schedule.json') == ctx.schedule_sha256
            and read_json(ctx.root / 'results/schedule.json') == ctx.schedule,
            'Schedule must be frozen before optimizer updates')
    first_update = None
    before_first = ctx.reference.train.cpu_tree(ctx.model.state_dict())
    for _ in range(updates):
        index = ctx.batch_indices[ctx.completed_updates]
        info = ctx.reference.train.update(ctx.model, ctx.optimizer,
                                          ctx.images.index_select(0, index),
                                          ctx.targets.index_select(0, index))
        ctx.completed_updates += 1
        if first_update is None:
            changed = [name for name, value in ctx.model.state_dict().items()
                       if not torch.equal(before_first[name], value.detach().cpu())]
            require(info['gradient_l2_norm'] > 0.0 and bool(changed), 'No finite nonzero learning update')
            first_update = {**info, 'finite_nonzero_gradient': True,
                            'changed_parameter_tensors': changed,
                            'actual_step': 2000 + ctx.completed_updates,
                            'batch_sample_ids': [ctx.sample_ids[i] for i in index.detach().cpu().tolist()]}
            del before_first
        if on_progress is not None and (ctx.completed_updates == 1
                                        or ctx.completed_updates % 100 == 0
                                        or ctx.completed_updates == 2000):
            prediction = predict_batched(ctx.reference, ctx.model, ctx.images)
            on_progress(ctx.completed_updates, info, prediction)
    return first_update


def run_branch(root, branch, device_name):
    root = Path(root).resolve()
    output = root / 'results' / branch
    require((root / 'results').is_dir() and not (root / 'results').is_symlink(),
            'Driver must create the ordinary owned results directory')
    require(not output.exists() and not output.is_symlink(), 'Branch output already exists; preserve this run')
    output.mkdir(exist_ok=False)
    started = time.perf_counter()
    ctx = prepare(root, branch, device_name)
    write_json(output / 'runtime.json', ctx.runtime)
    initial_prediction = predict_batched(ctx.reference, ctx.model, ctx.images)
    write_json(output / 'start_predictions.json', prediction_record(
        ctx.rows, initial_prediction, model_name=branch, step=2000))
    start_measurements = measurements(ctx.rows, native_xy(initial_prediction), ctx.dataset.joint_names)
    with (output / 'curve.jsonl').open('x', encoding='utf-8') as curve:
        def record(local, info, prediction):
            values = distance_stats(np.linalg.norm(native_xy(prediction) - ctx.labels, axis=-1))
            row = {'step': 2000 + local, 'additional_updates_completed': local,
                   'branch': branch, 'metric_scope': 'this_branch_training_pool_only',
                   'training_sample_count': len(ctx.rows),
                   'elapsed_seconds_in_worker': time.perf_counter() - started, **values}
            if info is not None:
                row.update(info)
            curve.write(json.dumps(row, sort_keys=True, allow_nan=False) + '\n')
            curve.flush()
            print(f"STEP72_TRAIN branch={branch} step={2000 + local}/4000 "
                  f"train_mean_px={row['mean_error_px']:.6f} train_max_px={row['max_error_px']:.6f}",
                  flush=True)

        record(0, None, initial_prediction)
        ctx.reference.train.sync(ctx.device)
        fit_started = time.perf_counter()
        first_update = run_iterations(ctx, ctx.experiment['additional_updates'], on_progress=record)
        ctx.reference.train.sync(ctx.device)
        fit_seconds = time.perf_counter() - fit_started
    require(ctx.completed_updates == 2000, 'Full frozen branch did not finish')
    prediction = predict_batched(ctx.reference, ctx.model, ctx.images)
    final_measurements = measurements(ctx.rows, native_xy(prediction), ctx.dataset.joint_names)
    require(current_bindings(ctx) == ctx.bindings, 'Bound source, images, labels or implementation changed')
    require(sha(root / 'results/schedule.json') == ctx.schedule_sha256, 'Frozen schedule changed during fitting')
    require(input_tensor_bindings(ctx.raw, ctx.labels, ctx.images, ctx.targets) == ctx.tensor_bindings,
            'Decoded training or supervision tensors changed')
    checkpoint = checkpoint_record(ctx, prediction, 4000)
    receipt = ctx.reference.train.save_checkpoint(output / 'final.pt', checkpoint)
    write_json(output / 'predictions.json', prediction_record(ctx.rows, prediction, model_name=branch, step=4000))
    report = {'schema': 'dancemotion.step72.branch_run.v1', 'status': 'STEP72_BRANCH_COMPLETE',
              'branch': branch, 'learning_rate': 0.001,
              'starting_step': 2000, 'additional_updates': 2000, 'final_step': 4000,
              'actual_optimizer_updates': ctx.completed_updates, 'training_image_exposures': 40000,
              'training_sample_count': len(ctx.rows),
              'training_world_states': 4 if branch == 'narrow' else 64,
              'experiment': ctx.experiment, 'runtime': ctx.runtime,
              'bindings': ctx.bindings, 'tensor_bindings': ctx.tensor_bindings,
              'schedule_sha256': ctx.schedule_sha256, 'initial_state': ctx.initial_state,
              'first_update_checks': first_update, 'start_measurements': start_measurements,
              'final_training_measurements': final_measurements,
              'final_checkpoint': receipt,
              'predictions_sha256': sha(output / 'predictions.json'),
              'start_predictions_sha256': sha(output / 'start_predictions.json'),
              'fit_seconds_including_checks': fit_seconds,
              'training_images_per_second_including_checks': 40000.0 / fit_seconds,
              'memory': ctx.reference.train.memory_record(ctx.device),
              'elapsed_seconds_in_worker': time.perf_counter() - started,
              'all_bound_files_unchanged': True, 'decoded_tensors_unchanged': True,
              'source_step69_fit_goal_met': False, 'reserved_prediction_performed': False,
              'checkpoint_selection': 'final_update4000_only', 'early_stopping': False,
              'independent_generalization_test': False,
              'evaluation_scope': 'Training-pool diagnostics only; reserved predictions require both completed final branches.'}
    write_json(output / 'report.json', report)
    print('STEP72_BRANCH_COMPLETE ' + branch, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--branch', required=True, choices=BRANCHES)
    parser.add_argument('--device', required=True, choices=('cpu', 'cuda:0'))
    args = parser.parse_args()
    output = args.root / 'results' / args.branch
    existed = output.exists() or output.is_symlink()
    try:
        run_branch(args.root, args.branch, args.device)
    except BaseException as error:
        if not existed and output.is_dir() and not output.is_symlink() and not (output / 'failure.json').exists():
            try:
                write_json(output / 'failure.json', {
                    'schema': 'dancemotion.step72.branch_failure.v1', 'status': 'STEP72_BRANCH_FAILED',
                    'branch': args.branch, 'success': False, 'exception_type': type(error).__name__,
                    'message': str(error), 'traceback': traceback.format_exc(),
                    'partial_outputs_preserved': True})
            except BaseException as secondary:
                print('STEP72_FAILURE_RECORD_UNAVAILABLE ' + str(secondary), flush=True)
        raise


if __name__ == '__main__':
    main()
