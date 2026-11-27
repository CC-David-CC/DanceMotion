"""Run one frozen Step70 learning-rate condition in its own process."""
from __future__ import annotations

import argparse
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from dm70_learning import (BRANCHES, prepare, native_xy, distance_stats,
                           prediction_record, measurements, checkpoint_record,
                           current_bindings, input_tensor_bindings, require, sha)


def run_iterations(ctx, updates, *, on_progress=None):
    """Execute actual inherited Adam updates; production passes the frozen 2,000.

The small CPU release test calls this same numerical loop for three updates.
It does not create a production completion report or a checkpoint at step 4,000.
"""
    require(type(updates) is int and 0 < updates <= ctx.experiment['additional_updates'],
            'Invalid bounded numerical update count')
    first_update = None
    before_first = ctx.reference.train.cpu_tree(ctx.model.state_dict())
    for local in range(1, updates + 1):
        info = ctx.reference.train.update(ctx.model, ctx.optimizer, ctx.images, ctx.targets)
        if local == 1:
            changed = [name for name, tensor in ctx.model.state_dict().items()
                       if not torch.equal(before_first[name], tensor.detach().cpu())]
            require(info['gradient_l2_norm'] > 0 and bool(changed),
                    'The continuation made no finite learning update')
            first_update = {**info, 'finite_nonzero_gradient': True, 'changed_parameter_tensors': changed}
            del before_first
        if on_progress is not None and (local == 1 or local % 100 == 0 or local == updates):
            prediction = ctx.reference.train.predict_normalized(ctx.model, ctx.images)
            on_progress(local, info, prediction)
    return first_update


def run_branch(runroot, branch, device):
    root = Path(runroot).resolve()
    output = root / 'results' / branch
    require((root / 'results').is_dir(), 'Driver must create the owned results directory')
    require(not output.exists() and not output.is_symlink(), 'Branch outputs already exist; preserve this run')
    output.mkdir(exist_ok=False)
    started = time.perf_counter()
    ctx = prepare(root, branch, device)
    write = ctx.reference.train.write_json
    write(output / 'runtime.json', ctx.runtime)
    write(output / 'start_predictions.json', prediction_record(ctx, ctx.initial_prediction, 2000))
    start_measurements = measurements(ctx, native_xy(ctx.initial_prediction))
    with (output / 'curve.jsonl').open('x', encoding='utf-8') as curve:
        import json

        def record(local, info, prediction):
            xy = native_xy(prediction)
            summary = distance_stats(np.linalg.norm(xy - ctx.data['targets_xy'], axis=-1))
            row = {'step': 2000 + local, 'additional_updates_completed': local,
                   'elapsed_seconds_in_worker': time.perf_counter() - started, **summary}
            if info is not None:
                row.update(info)
            curve.write(json.dumps(row, sort_keys=True, allow_nan=False) + '\n')
            curve.flush()
            print(f"STEP70_FIT branch={branch} step={row['step']}/4000 "
                  f"mean_px={row['mean_error_px']:.6f} max_px={row['max_error_px']:.6f} "
                  f"above_8px={row['above_8px_count']}", flush=True)

        record(0, None, ctx.initial_prediction)
        ctx.reference.train.sync(ctx.device)
        fit_started = time.perf_counter()
        first_update = run_iterations(ctx, ctx.experiment['additional_updates'], on_progress=record)
        ctx.reference.train.sync(ctx.device)
        fit_seconds = time.perf_counter() - fit_started
    final_prediction = ctx.reference.train.predict_normalized(ctx.model, ctx.images)
    final_measurements = measurements(ctx, native_xy(final_prediction))
    checkpoint = checkpoint_record(ctx, final_prediction, 4000)
    receipt = ctx.reference.train.save_checkpoint(output / 'final.pt', checkpoint)
    write(output / 'predictions.json', prediction_record(ctx, final_prediction, 4000))
    require(current_bindings(ctx) == ctx.bindings, 'Source, inputs or implementation changed during continuation')
    require(input_tensor_bindings(ctx.data, ctx.images, ctx.targets) == ctx.tensor_bindings,
            'Decoded input or supervision tensors changed during continuation')
    report = {'schema': 'dancemotion.step70.branch_run.v1', 'status': 'STEP70_BRANCH_COMPLETE',
              'branch': branch, 'learning_rate': ctx.learning_rate,
              'starting_step': 2000, 'additional_updates': 2000, 'final_step': 4000,
              'actual_optimizer_updates': 2000, 'experiment': ctx.experiment,
              'runtime': ctx.runtime, 'bindings': ctx.bindings, 'tensor_bindings': ctx.tensor_bindings,
              'initial_state': ctx.initial_state, 'first_update_checks': first_update,
              'source_prediction_comparison': ctx.source_prediction_comparison,
              'start_measurements': start_measurements, **final_measurements,
              'final_checkpoint': receipt, 'predictions_sha256': sha(output / 'predictions.json'),
              'start_predictions_sha256': sha(output / 'start_predictions.json'),
              'fit_seconds_including_checks': fit_seconds,
              'training_images_per_second_including_checks': 2000 * len(ctx.sample_ids) / fit_seconds,
              'memory': ctx.reference.train.memory_record(ctx.device),
              'elapsed_seconds_in_worker': time.perf_counter() - started,
              'all_bound_files_unchanged': True, 'decoded_tensors_unchanged': True,
              'source_step69_fit_goal_met': False, 'independent_generalization_test': False,
              'evaluation_scope': 'The same twenty images used by the original fit and both continuations.'}
    write(output / 'report.json', report)
    print('STEP70_BRANCH_COMPLETE ' + branch + ' fit_goal_met=' + str(report['fit_goal_met']).lower(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runroot', required=True, type=Path)
    parser.add_argument('--branch', required=True, choices=tuple(BRANCHES))
    parser.add_argument('--device', required=True, choices=('cpu', 'cuda:0'))
    args = parser.parse_args()
    try:
        run_branch(args.runroot, args.branch, args.device)
    except BaseException as error:
        output = args.runroot / 'results' / args.branch
        if output.is_dir() and not (output / 'failure.json').exists():
            try:
                from dm70_learning import bind_reference
                ref = bind_reference(args.runroot)
                ref.train.write_json(output / 'failure.json', {
                    'schema': 'dancemotion.step70.branch_failure.v1', 'status': 'STEP70_BRANCH_FAILED',
                    'branch': args.branch, 'success': False,
                    'exception_type': type(error).__name__, 'message': str(error),
                    'traceback': traceback.format_exc(), 'partial_outputs_preserved': True})
            except BaseException as secondary:
                print('STEP70_BRANCH_FAILURE_REPORT_UNAVAILABLE ' + str(secondary), flush=True)
        raise


if __name__ == '__main__':
    main()
