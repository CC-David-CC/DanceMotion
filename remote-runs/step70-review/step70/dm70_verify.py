"""Read both final Step70 checkpoints and verify the paired comparison."""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from dm70_learning import (BRANCHES, SOURCE_SHA256, prepare, current_bindings,
                           input_tensor_bindings, state_digest, native_xy,
                           load_branch_checkpoint, read_prediction, measurements,
                           require, sha, encoded)


def assert_summary_equal(expected, observed, name):
    require(encoded(expected) == encoded(observed), name + ' differs from the saved prediction values')


def verify(runroot, device):
    started = time.perf_counter()
    root = Path(runroot).resolve()
    output = root / 'results'
    require(output.is_dir() and not (output / 'verification.json').exists(), 'Missing or occupied verification output')
    # One preparation supplies the exact current-environment source readback and
    # reference data. It makes no optimizer update and does not call Step69's
    # same-environment verifier with a substituted device.
    ctx = prepare(root, 'control', device)
    ref = ctx.reference
    baseline_xy = read_prediction(ref.root / 'results/predictions.json', ctx, step=2000, source=True)
    baseline = measurements(ctx, baseline_xy)
    require(baseline['fit_goal_met'] is False, 'Original Step69 fit failure changed')
    baseline.update(source_step69_fit_goal_met=False, source_checkpoint_sha256=SOURCE_SHA256,
                    original_predictions_sha256=sha(ref.root / 'results/predictions.json'),
                    current_environment_readback=measurements(ctx, native_xy(ctx.initial_prediction)),
                    current_environment_prediction_comparison=ctx.source_prediction_comparison)
    common_keys = ('model_sha256', 'adam_before_learning_rate_sha256', 'active_rng_sha256',
                   'cpu_rng_restored', 'source_cuda_rng_applied')
    branches, reports = {}, {}
    for branch, rate in BRANCHES.items():
        directory = output / branch
        report = ref.data.read_json(directory / 'report.json')
        reports[branch] = report
        require(report['schema'] == 'dancemotion.step70.branch_run.v1'
                and report['status'] == 'STEP70_BRANCH_COMPLETE'
                and report['branch'] == branch and report['learning_rate'] == rate,
                'Missing or foreign completed branch: ' + branch)
        require((report['starting_step'], report['additional_updates'], report['final_step'],
                 report['actual_optimizer_updates']) == (2000, 2000, 4000, 2000),
                'Branch update budget changed')
        require(report['experiment'] == ctx.experiment and report['bindings'] == ctx.bindings
                and report['tensor_bindings'] == ctx.tensor_bindings
                and report['all_bound_files_unchanged'] is True
                and report['decoded_tensors_unchanged'] is True,
                'A branch used changed source, inputs or code')
        require(report['source_step69_fit_goal_met'] is False and report['independent_generalization_test'] is False,
                'Branch changed source/evaluation status')
        ref.train.compare_environment(report['runtime'], ctx.runtime)
        initial = report['initial_state']
        require(all(initial[key] == ctx.initial_state[key] for key in common_keys),
                'Branches did not start from the same original model/Adam/RNG state')
        for check in ('model_matches_source_exactly', 'adam_matches_source_before_rate_exactly', 'only_learning_rate_changed'):
            require(initial[check]['all_values_within_tolerance'] is True
                    and initial[check]['max_absolute_tensor_difference'] == 0.0
                    and initial[check]['atol'] == initial[check]['rtol'] == 0.0,
                    'Source restoration or learning-rate-only change was not exact')
        expected_adam = copy.deepcopy(ctx.source['optimizer_state'])
        for group in expected_adam['param_groups']:
            group['lr'] = rate
        require(initial['adam_after_learning_rate_sha256'] == state_digest(expected_adam),
                'A condition changed more than the declared learning rate')
        first_update = report['first_update_checks']
        require(first_update['finite_nonzero_gradient'] is True
                and math.isfinite(first_update['gradient_l2_norm']) and first_update['gradient_l2_norm'] > 0
                and bool(first_update['changed_parameter_tensors']), 'Missing real finite continuation update')

        start_xy = read_prediction(directory / 'start_predictions.json', ctx, step=2000, branch=branch)
        require(sha(directory / 'start_predictions.json') == report['start_predictions_sha256'],
                'Saved starting predictions detached from branch report')
        start_gap = float(np.max(np.abs(start_xy - native_xy(ctx.initial_prediction))))
        require(start_gap <= 0.002, 'A branch started with different image predictions')
        assert_summary_equal(report['start_measurements'], measurements(ctx, start_xy), 'Starting metrics')

        checkpoint_path = directory / 'final.pt'
        checkpoint = load_branch_checkpoint(checkpoint_path, ctx, branch=branch)
        require(checkpoint['runtime'] == report['runtime'] and checkpoint['initial_state'] == initial,
                'Final checkpoint detached from its branch execution')
        expected_receipt = {'path': 'final.pt', 'sha256': sha(checkpoint_path),
                            'bytes': checkpoint_path.stat().st_size, 'step': 4000}
        require(report['final_checkpoint'] == expected_receipt, 'Final checkpoint bytes differ from branch receipt')
        model = ref.model.build_model().to(ctx.device)
        model.load_state_dict(checkpoint['model_state'], strict=True)
        optimizer = ref.train.optimizer_for(model)
        optimizer.load_state_dict(copy.deepcopy(checkpoint['optimizer_state']))
        readback = {'model': ref.train.compare_tree(checkpoint['model_state'], model.state_dict(), atol=0.0, rtol=0.0),
                    'optimizer': ref.train.compare_tree(checkpoint['optimizer_state'], optimizer.state_dict(), atol=0.0, rtol=0.0)}
        actual_adam = optimizer.state_dict()
        require(len(actual_adam['state']) == len(list(model.parameters())) and all(
            float(value['step'].detach().cpu().item()) == 4000.0 for value in actual_adam['state'].values()),
            'Final Adam state is incomplete or not at update 4000')
        require(len(actual_adam['param_groups']) == 1 and actual_adam['param_groups'][0]['lr'] == rate,
                'Final Adam learning rate differs from its condition')
        prediction = ref.train.predict_normalized(model, ctx.images)
        readback['prediction'] = ref.train.compare_tree(checkpoint['prediction_normalized'], prediction)
        fresh_xy = native_xy(prediction)
        recorded_xy = read_prediction(directory / 'predictions.json', ctx, step=4000, branch=branch)
        require(sha(directory / 'predictions.json') == report['predictions_sha256'],
                'Final predictions detached from branch report')
        prediction_gap = float(np.max(np.abs(fresh_xy - recorded_xy)))
        require(prediction_gap <= 0.002, 'Fresh checkpoint inference differs from recorded pixels')
        measured = measurements(ctx, recorded_xy)
        fresh_measured = measurements(ctx, fresh_xy)
        require(fresh_measured['fit_goal_met'] == measured['fit_goal_met'],
                'Checkpoint readback changes the fixed fit outcome at its threshold')
        assert_summary_equal({key: report[key] for key in measured}, measured, 'Final metrics')

        curve = [json.loads(line, object_pairs_hook=ref.data._pairs, parse_constant=ref.data._bad_number)
            for line in (directory / 'curve.jsonl').read_text(encoding='utf-8').splitlines()]
        expected_local_steps = [0, 1, *range(100, 2001, 100)]
        require([row['additional_updates_completed'] for row in curve] == expected_local_steps
                and [row['step'] for row in curve] == [2000 + n for n in expected_local_steps],
                'Recorded fixed-budget progress inventory differs')
        for row in curve:
            require(row['joint_observations'] == 640 and all(math.isfinite(row[key]) for key in
                    ('mean_error_px', 'max_error_px', 'mean_squared_euclidean_error_px2')),
                    'Nonfinite or partial progress metrics')
        require(curve[-1]['mean_error_px'] == measured['fit_metrics']['mean_error_px']
                and curve[-1]['max_error_px'] == measured['fit_metrics']['max_error_px']
                and curve[-1]['above_8px_count'] == measured['above_8px_count'],
                'Final curve point differs from final predictions')

        branches[branch] = {**measured, 'learning_rate': rate, 'starting_step': 2000,
                            'additional_updates': 2000, 'final_step': 4000,
                            'checkpoint_readback': readback,
                            'fresh_checkpoint_fit_metrics': fresh_measured['fit_metrics'],
                            'fresh_checkpoint_fit_goal_met': fresh_measured['fit_goal_met'],
                            'maximum_saved_prediction_difference_px': prediction_gap,
                            'maximum_start_prediction_difference_px': start_gap,
                            'final_checkpoint_sha256': expected_receipt['sha256'],
                            'predictions_sha256': report['predictions_sha256'],
                            'runtime': report['runtime'], 'memory': report['memory'],
                            'fit_seconds_including_checks': report['fit_seconds_including_checks'],
                            'training_images_per_second_including_checks': report['training_images_per_second_including_checks']}
        del checkpoint, model, optimizer
        print('STEP70_BRANCH_CHECKPOINT_VERIFIED ' + branch, flush=True)

    # These are equality checks of actual completed workers, not only declarations
    # in experiment.json. The lower-rate condition may still miss the fit goal.
    ref.train.compare_environment(reports['control']['runtime'], reports['lower_lr']['runtime'])
    require(all(reports['control']['initial_state'][key] == reports['lower_lr']['initial_state'][key]
                for key in common_keys), 'Completed branches have different starting states')
    require(reports['control']['tensor_bindings'] == reports['lower_lr']['tensor_bindings'],
            'Completed branches decoded different input tensors')
    require(current_bindings(ctx) == ctx.bindings
            and input_tensor_bindings(ctx.data, ctx.images, ctx.targets) == ctx.tensor_bindings,
            'Source, implementation or input tensors changed during verification')
    comparison = {
        'lower_lr_minus_control_mean_error_px': branches['lower_lr']['fit_metrics']['mean_error_px'] - branches['control']['fit_metrics']['mean_error_px'],
        'lower_lr_minus_control_max_error_px': branches['lower_lr']['fit_metrics']['max_error_px'] - branches['control']['fit_metrics']['max_error_px'],
        'lower_lr_minus_control_above_8px_count': branches['lower_lr']['above_8px_count'] - branches['control']['above_8px_count'],
        'interpretation_scope': 'One source checkpoint, one fixed continuation budget, the same twenty fit images and the same current environment. This does not establish an optimal learning rate or independent generalization.'}
    record = {'schema': 'dancemotion.step70.paired_checkpoint_verification.v1',
              'status': 'STEP70_PAIRED_CHECKPOINTS_VERIFIED',
              'common_start_verified': True, 'strict_runtime_match': True,
              'experiment': ctx.experiment, 'bindings': ctx.bindings, 'tensor_bindings': ctx.tensor_bindings,
              'baseline': baseline, 'branches': branches, 'comparison': comparison,
              'verification_runtime': ctx.runtime, 'elapsed_seconds': time.perf_counter() - started,
              'sample_count': 20, 'joint_observations': 640, 'source_family_count': 1,
              'source_step69_fit_goal_met': False, 'source_training_approval_changed': False,
              'independent_generalization_test': False,
              'original_checkpoint_and_inputs_unchanged': True,
              'camera_groups_used_only_for_evaluation': True,
              'learning_rate_is_only_between_branch_intervention': True,
              'solved_affine_diagnostic_head_used_as_start': False,
              'no_automatic_budget_extension_or_checkpoint_selection': True}
    ref.train.write_json(output / 'verification.json', record)
    print('STEP70_PAIRED_CHECKPOINTS_VERIFIED', flush=True)
    for branch in BRANCHES:
        metric = branches[branch]['fit_metrics']
        print(f"STEP70_RESULT {branch} mean_px={metric['mean_error_px']:.6f} "
              f"max_px={metric['max_error_px']:.6f} fit_goal_met={str(branches[branch]['fit_goal_met']).lower()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runroot', required=True, type=Path)
    parser.add_argument('--device', required=True, choices=('cpu', 'cuda:0'))
    args = parser.parse_args()
    try:
        verify(args.runroot, args.device)
    except BaseException as error:
        output = args.runroot / 'results'
        if output.is_dir() and not (output / 'verification_failure.json').exists():
            try:
                from dm70_learning import bind_reference
                bind_reference(args.runroot).train.write_json(output / 'verification_failure.json', {
                    'schema': 'dancemotion.step70.verification_failure.v1', 'success': False,
                    'exception_type': type(error).__name__, 'message': str(error),
                    'traceback': traceback.format_exc(), 'partial_outputs_preserved': True})
            except BaseException as secondary:
                print('STEP70_VERIFICATION_FAILURE_REPORT_UNAVAILABLE ' + str(secondary), flush=True)
        raise


if __name__ == '__main__':
    main()
