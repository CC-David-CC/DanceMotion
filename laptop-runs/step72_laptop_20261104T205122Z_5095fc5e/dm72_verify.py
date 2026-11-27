"""Fresh-process final-only comparison after BOTH Step72 branches finish.

This is the first component that predicts reserved recordings. They are related
fixed-stance performances within one source family, not independent motion
families. Nothing here selects a checkpoint, resumes fitting or promotes data.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time
import traceback

from dm72_learning import (BRANCHES, SOURCE_SHA256, READBACK_ATOL_PX, prepare,
                           ordered_rows, decode_rows, tensors_from_arrays,
                           input_tensor_bindings, state_digest, load_final_checkpoint,
                           native_xy, measurements, distance_stats, prediction_record,
                           current_bindings, require, read_json, write_json, safe_file, sha)

import numpy as np
import torch


def read_completed_reports(root):
    """No dataset inference is permitted until both immutable final runs exist."""
    reports = {}
    for branch in BRANCHES:
        folder = Path(root) / 'results' / branch
        report = read_json(safe_file(root, f'results/{branch}/report.json'))
        require(report.get('schema') == 'dancemotion.step72.branch_run.v1'
                and report.get('status') == 'STEP72_BRANCH_COMPLETE' and report.get('branch') == branch,
                'Both complete branch reports must exist before reserved inference')
        require(report['actual_optimizer_updates'] == report['additional_updates'] == 2000
                and report['starting_step'] == 2000 and report['final_step'] == 4000
                and report['training_image_exposures'] == 40000
                and report['training_sample_count'] == (20 if branch == 'narrow' else 320)
                and report['training_world_states'] == (4 if branch == 'narrow' else 64)
                and report['learning_rate'] == 0.001 and report['reserved_prediction_performed'] is False
                and report['checkpoint_selection'] == 'final_update4000_only'
                and report['early_stopping'] is False, 'Completed branch budget or role differs')
        require(report['final_checkpoint']['sha256'] == sha(safe_file(root, f'results/{branch}/final.pt'))
                and report['predictions_sha256'] == sha(safe_file(root, f'results/{branch}/predictions.json'))
                and report['start_predictions_sha256'] == sha(safe_file(root, f'results/{branch}/start_predictions.json')),
                'Completed branch evidence changed')
        curve = [read_json_line(line) for line in (folder / 'curve.jsonl').read_text().splitlines()]
        require([row['step'] for row in curve] == [2000, 2001] + list(range(2100, 4001, 100)),
                'Training progress omitted or added frozen updates')
        require(all(row['branch'] == branch and row['metric_scope'] == 'this_branch_training_pool_only'
                    and row['training_sample_count'] == report['training_sample_count']
                    and row['additional_updates_completed'] == row['step'] - 2000 for row in curve),
                'Progress metrics escaped their training cohort')
        require(curve[-1]['mean_error_px']
                == report['final_training_measurements']['groups']['all']['mean_error_px'],
                'Final progress and branch report differ')
        require(report['first_update_checks']['finite_nonzero_gradient'] is True
                and report['first_update_checks']['gradient_l2_norm'] > 0.0
                and report['first_update_checks']['changed_parameter_tensors'],
                'Real finite learning update evidence is missing')
        reports[branch] = report
    return reports


def read_json_line(line):
    import json
    value = json.loads(line)
    # Reject nonfinite numbers using the same finite encoding contract.
    json.dumps(value, allow_nan=False)
    return value


def runtime_numerics_equal(a, b):
    keys = ('torch_version', 'numpy_version', 'pillow_version', 'device', 'cuda_build',
            'cudnn_version', 'deterministic_algorithms', 'cudnn_benchmark',
            'cudnn_deterministic', 'cudnn_allow_tf32', 'float32_matmul_precision',
            'CUBLAS_WORKSPACE_CONFIG', 'intraop_threads', 'interop_threads',
            'mixed_precision', 'torch_compile', 'gpu')
    return all(a.get(key) == b.get(key) for key in keys)


def complete_model_checks(ctx, reports):
    checkpoints, models, checks = {}, {'source': ctx.model}, {}
    ctx.reference.train.compare_environment(reports['narrow']['runtime'], reports['broad']['runtime'])
    lookup = {row['sample_id']: i for i, row in enumerate(ctx.rows)}
    expected_model = state_digest(ctx.source['model_state'])
    expected_adam = state_digest(ctx.source['optimizer_state'])
    for branch in BRANCHES:
        report = reports[branch]
        checkpoint = load_final_checkpoint(ctx.root / 'results' / branch / 'final.pt', ctx, branch)
        require(report['bindings'] == checkpoint['bindings'] == ctx.bindings
                and report['experiment'] == checkpoint['experiment'] == ctx.experiment
                and report['schedule_sha256'] == checkpoint['schedule_sha256'] == ctx.schedule_sha256
                and report['initial_state'] == checkpoint['initial_state']
                and report['runtime'] == checkpoint['runtime']
                and report['tensor_bindings'] == checkpoint['tensor_bindings'], 'Branch report/checkpoint bindings differ')
        first_states = (ctx.schedule['narrow']['batch_world_state_ids'] if branch == 'narrow'
                        else ctx.schedule['broad']['batch_world_state_ids'][0])
        expected_first_samples = [sample for world in first_states
                                  for sample in ctx.schedule['state_sample_ids'][world]]
        require(report['first_update_checks']['actual_step'] == 2001
                and report['first_update_checks']['batch_sample_ids'] == expected_first_samples,
                'First optimizer update used a different frozen batch')
        initial = checkpoint['initial_state']
        require(initial['model_sha256'] == expected_model and initial['adam_sha256'] == expected_adam
                and initial['learning_rate_changed'] is False, 'Branches did not start from the exact same model and Adam state')
        for key in ('model_matches_source_exactly', 'adam_matches_source_exactly'):
            require(initial[key]['atol'] == initial[key]['rtol'] == 0.0
                    and initial[key]['max_absolute_tensor_difference'] == 0.0
                    and initial[key]['all_values_within_tolerance'] is True, 'Exact source-state restoration was not established')
        active_source_rng = {'cpu': ctx.source['rng_state']['cpu'],
                             'selected_cuda': ctx.source['rng_state']['selected_cuda']
                             if report['runtime']['device'] == 'cuda:0' else None}
        require(initial['active_rng_sha256'] == state_digest(active_source_rng), 'Source active RNG state changed')
        require(state_digest(checkpoint['rng_state']) == initial['active_rng_sha256'],
                'Unexpected model RNG consumption in the deterministic architecture')
        rows = ordered_rows(ctx.dataset, role='training', narrow=branch == 'narrow')
        indices = [lookup[row['sample_id']] for row in rows]
        device_indices = torch.tensor(indices, device=ctx.device, dtype=torch.long)
        observed_tensors = input_tensor_bindings(ctx.raw[indices], ctx.labels[indices],
                                                 ctx.images.index_select(0, device_indices),
                                                 ctx.targets.index_select(0, device_indices))
        for key in ('decoded_rgb_uint8_nhwc', 'normalized_targets_float32_njc', 'native_targets_float64_njc'):
            require(checkpoint['tensor_bindings'][key] == observed_tensors[key], 'Fresh verifier decoded different training data: ' + key)
        same_runtime = runtime_numerics_equal(report['runtime'], ctx.runtime)
        rgb_equal = checkpoint['tensor_bindings']['normalized_rgb_float32_nchw'] == observed_tensors['normalized_rgb_float32_nchw']
        require(not same_runtime or rgb_equal, 'Same-runtime normalized RGB tensor changed')
        # Logical state checks include Adam reload, not merely the serialized step label.
        model = ctx.reference.model.build_model().to(ctx.device)
        model.load_state_dict(checkpoint['model_state'], strict=True)
        optimizer = ctx.reference.train.optimizer_for(model)
        import copy
        optimizer.load_state_dict(copy.deepcopy(checkpoint['optimizer_state']))
        reload_checks = {
            'model': ctx.reference.train.compare_tree(checkpoint['model_state'], model.state_dict(), atol=0.0, rtol=0.0),
            'adam': ctx.reference.train.compare_tree(checkpoint['optimizer_state'], optimizer.state_dict(), atol=0.0, rtol=0.0)}
        del optimizer
        stored = checkpoint['training_prediction_normalized']
        require(stored.shape == (len(rows), 32, 2) and torch.isfinite(stored).all().item(), 'Invalid checkpoint training predictions')
        expected_record = prediction_record(rows, stored, model_name=branch, step=4000)
        require(read_json(ctx.root / 'results' / branch / 'predictions.json') == expected_record,
                'Saved predictions detached from checkpoint training predictions')
        require(measurements(rows, native_xy(stored), ctx.dataset.joint_names)
                == report['final_training_measurements'], 'Branch metrics detached from actual saved predictions')
        checks[branch] = {'state_readback': reload_checks, 'same_numerical_runtime_as_training': same_runtime,
                          'normalized_rgb_tensor_hash_equal': rgb_equal,
                          'original_decoded_RGB_and_targets_equal': True,
                          'verifier_tensor_bindings': observed_tensors}
        checkpoints[branch], models[branch] = checkpoint, model
    require(checkpoints['narrow']['initial_state'] == checkpoints['broad']['initial_state'],
            'Paired initial numerical states differ')
    return checkpoints, models, checks


def infer_all(ctx, models, rows):
    predictions = {name: [] for name in models}
    for start in range(0, len(rows), 20):
        batch = rows[start:start + 20]
        raw, labels = decode_rows(ctx.root, batch)
        images, _ = tensors_from_arrays(raw, labels, ctx.device)
        for name, model in models.items():
            predictions[name].append(ctx.reference.train.predict_normalized(model, images))
    return {name: torch.cat(values, dim=0) for name, values in predictions.items()}


def original_render_audit(ctx, rows, predictions):
    """Observe producer drift on the original20 known training anchors only."""
    from PIL import Image
    fresh = {(r['case_id'], r['source_frame'], r['camera_id']): i for i, r in enumerate(rows)
             if r['narrow_fit']}
    historical = {(r['case_id'], r['source_frame'], r['camera_id']): i for i, r in enumerate(rows)
                  if r['role'] == 'historical'}
    require(fresh.keys() == historical.keys() and len(fresh) == 20, 'Fresh/historical anchor association differs')
    xy = native_xy(predictions['source'])
    result = []
    for key in sorted(fresh):
        a, b = fresh[key], historical[key]
        with Image.open(safe_file(ctx.root, rows[a]['image_path'])) as im:
            current = np.asarray(im, dtype=np.int16)
        with Image.open(safe_file(ctx.root, rows[b]['image_path'])) as im:
            old = np.asarray(im, dtype=np.int16)
        difference = np.abs(current - old)
        label_gap = np.linalg.norm(np.asarray(rows[a]['pixel_xy']) - np.asarray(rows[b]['pixel_xy']), axis=-1)
        prediction_gap = np.linalg.norm(xy[a] - xy[b], axis=-1)
        result.append({'case_id': key[0], 'source_frame': key[1], 'camera_id': key[2],
                       'fresh_sample_id': rows[a]['sample_id'], 'historical_sample_id': rows[b]['sample_id'],
                       'png_bytes_equal': rows[a]['image_sha256'] == rows[b]['image_sha256'],
                       'native_rgb_pixels_equal': bool(np.array_equal(current, old)),
                       'native_rgb_mean_absolute_channel_difference_0_to_255': float(difference.mean()),
                       'native_rgb_max_absolute_channel_difference_0_to_255': int(difference.max()),
                       'native_rgb_changed_pixel_fraction': float(np.mean(np.any(difference != 0, axis=-1))),
                       'maximum_label_joint_difference_px': float(label_gap.max()),
                       'source_model_prediction_difference': distance_stats(prediction_gap)})
    return {'scope': 'Same original four world states newly rendered in the common current producer; historical originals remain immutable.',
            'historical_step70_bitwise_replay_claimed': False,
            'same_source_model_used_on_both_render_versions': True, 'per_image': result}


def cohort_results(ctx, rows, prediction):
    xy = native_xy(prediction)
    selectors = {'training': [i for i, r in enumerate(rows) if r['role'] == 'training'],
                 'narrow_fit': [i for i, r in enumerate(rows) if r['narrow_fit']],
                 'expanded_only': [i for i, r in enumerate(rows) if r['role'] == 'training' and not r['narrow_fit']],
                 'reserved': [i for i, r in enumerate(rows) if r['role'] == 'reserved'],
                 'historical': [i for i, r in enumerate(rows) if r['role'] == 'historical']}
    cohorts = {name: measurements([rows[i] for i in indices], xy[indices], ctx.dataset.joint_names)
               for name, indices in selectors.items()}
    novelty = []
    worlds = list(dict.fromkeys(rows[i]['world_state_id'] for i in selectors['reserved']))
    for world in worlds:
        indices = [i for i in selectors['reserved'] if rows[i]['world_state_id'] == world]
        members = [rows[i] for i in indices]
        error = np.linalg.norm(xy[indices] - np.asarray([r['pixel_xy'] for r in members]), axis=-1)
        novelty.append({'world_state_id': world, 'case_id': members[0]['case_id'],
                        'source_frame': members[0]['source_frame'],
                        'nearest_training_pose_rms_m': members[0]['nearest_training_pose_rms_m'],
                        'sample_count': len(members), **distance_stats(error)})
    original = cohorts['historical']['groups']['all']
    return {'cohorts': cohorts, 'reserved_pose_distance_vs_error': novelty,
            'historical_original_fit_criteria': {
                'mean_error_px_at_most': 2.0, 'max_error_px_at_most': 8.0,
                'goal_met_by_this_checkpoint_on_historical20':
                    original['mean_error_px'] <= 2.0 and original['max_error_px'] <= 8.0,
                'source_step69_historical_report_goal_met': False,
                'original_reports_modified': False}}


def verify(root, device_name):
    root = Path(root).resolve()
    output = root / 'results'
    require(output.is_dir() and not (output / 'verification.json').exists(), 'Verification already exists or results are missing')
    require(not (output / 'evaluation').exists() and not (output / 'evaluation').is_symlink(),
            'Evaluation outputs already exist; preserve them')
    started = time.perf_counter()
    reports = read_completed_reports(root)
    # prepare restores the source model and reads TRAINING images only.
    ctx = prepare(root, 'broad', device_name)
    checkpoints, models, checks = complete_model_checks(ctx, reports)
    rows = ctx.dataset.rows
    # Both fixed final checkpoints have now been read and fully validated.
    predictions = infer_all(ctx, models, rows)
    by_id = {row['sample_id']: i for i, row in enumerate(rows)}
    historical_lookup = {(row['case_id'], row['source_frame'], row['camera_id']): i
                         for i, row in enumerate(rows) if row['role'] == 'historical'}
    historical_indices = [historical_lookup[(row['case'], row['source_frame'], row['camera_id'])]
                          for row in ctx.dataset.original['rows']]
    source_historical_gap = native_xy(predictions['source'][historical_indices]) \
        - native_xy(ctx.source['prediction_normalized'])
    require(np.max(np.abs(source_historical_gap)) <= READBACK_ATOL_PX,
            'Original Step69 inference on its immutable twenty images did not reproduce')
    source_history_check = {
        'maximum_absolute_coordinate_difference_px': float(np.max(np.abs(source_historical_gap))),
        'maximum_joint_euclidean_difference_px': float(np.linalg.norm(source_historical_gap, axis=-1).max()),
        'absolute_coordinate_tolerance_px': READBACK_ATOL_PX,
        'same_original_image_bytes_and_labels': True,
        'scope': 'Observed original-checkpoint readback on the original20 images; no cross-platform bitwise claim.'}
    for branch in BRANCHES:
        indices = [by_id[sample] for sample in checkpoints[branch]['training_sample_ids']]
        gap = native_xy(predictions[branch][indices]) - native_xy(checkpoints[branch]['training_prediction_normalized'])
        maximum = float(np.max(np.abs(gap)))
        require(maximum <= READBACK_ATOL_PX, 'Fresh checkpoint prediction differs beyond the declared readback tolerance')
        checks[branch]['prediction_readback'] = {
            'maximum_absolute_coordinate_difference_px': maximum,
            'maximum_joint_euclidean_difference_px': float(np.linalg.norm(gap, axis=-1).max()),
            'absolute_coordinate_tolerance_px': READBACK_ATOL_PX,
            'scope': 'Observed checkpoint readback; cross-device bitwise equivalence is not assumed.'}
        start = read_json(root / 'results' / branch / 'start_predictions.json')
        expected_rows = ordered_rows(ctx.dataset, role='training', narrow=branch == 'narrow')
        require(start['schema'] == 'dancemotion.step72.predictions.v1' and start['model'] == branch
                and start['step'] == 2000 and [r['sample_id'] for r in start['rows']]
                == [r['sample_id'] for r in expected_rows], 'Starting prediction record differs')
        start_xy = np.asarray([r['pixel_xy'] for r in start['rows']], dtype=np.float64)
        source_gap = native_xy(predictions['source'][indices]) - start_xy
        require(np.max(np.abs(source_gap)) <= READBACK_ATOL_PX, 'Starting predictions do not reproduce the actual source model')
        checks[branch]['source_start_prediction_maximum_coordinate_difference_px'] = float(np.max(np.abs(source_gap)))
    result_models = {}
    for name in ('source', 'narrow', 'broad'):
        result_models[name] = {'step': 2000 if name == 'source' else 4000,
                               'checkpoint_sha256': SOURCE_SHA256 if name == 'source'
                               else sha(root / 'results' / name / 'final.pt'),
                               **cohort_results(ctx, rows, predictions[name])}
    narrow = result_models['narrow']['cohorts']['reserved']['equal_case_mean_error_px']
    broad = result_models['broad']['cohorts']['reserved']['equal_case_mean_error_px']
    comparison = {'primary_metric': 'equal_weight_mean_of_reserved_recording_mean_native_pixel_joint_error',
                  'primary_scope': 'All160 frozen reserved observations, all32 joints; related fixed-stance source family.',
                  'narrow_mean_error_px': narrow, 'broad_mean_error_px': broad,
                  'broad_minus_narrow_px': broad - narrow,
                  'relative_reduction_percent': 100.0 * (narrow - broad) / narrow if narrow else None,
                  'automatic_promotion': False, 'checkpoint_selection_performed': False,
                  'independent_generalization_test': False, 'statistical_significance_claimed': False}
    audit = original_render_audit(ctx, rows, predictions)
    require(current_bindings(ctx) == ctx.bindings and sha(output / 'schedule.json') == ctx.schedule_sha256,
            'Bound files changed during verification')
    evaluation = output / 'evaluation'
    evaluation.mkdir(exist_ok=False)
    prediction_files = {}
    for name in ('source', 'narrow', 'broad'):
        path = evaluation / (name + '_predictions.json')
        write_json(path, prediction_record(rows, predictions[name], model_name=name,
                                          step=2000 if name == 'source' else 4000))
        prediction_files[name] = {'path': path.relative_to(root).as_posix(), 'sha256': sha(path)}
    report = {'schema': 'dancemotion.step72.final_verification.v1',
              'status': 'STEP72_FINAL_COMPARISON_VERIFIED', 'execution_complete': True,
              'source_step69_fit_goal_met': False, 'source_reports_modified': False,
              'runtime': ctx.runtime, 'bindings': ctx.bindings,
              'schedule_sha256': ctx.schedule_sha256,
              'both_final_checkpoints_validated_before_reserved_inference': True,
              'same_numerical_runtime_for_both_training_branches': True,
              'model_spec': ctx.reference.model.MODEL_SPEC,
              'models': result_models, 'comparisons': comparison,
              'checkpoint_checks': checks, 'prediction_files': prediction_files,
              'original_source_checkpoint_readback': source_history_check,
              'original_render_audit': audit,
              'reserved_geometry_rechecks': ctx.dataset.novelty_rechecks,
              'independent_generalization_test': False,
              'source_family_count': 1, 'source_split_assignment': 'unassigned',
              'source_training_approval_changed': False,
              'visibility_used_as_joint_mask': False,
              'memory': ctx.reference.train.memory_record(ctx.device),
              'elapsed_seconds': time.perf_counter() - started,
              'limitations': [
                  'The comparison changes training sample coverage and repeat frequency at a fixed update/exposure budget.',
                  'Reserved performances share physical/controller ancestry with training performances.',
                  'Both arms use one fresh render producer; the narrow control is a new render of the original four states.',
                  'Sampling more timestamps also samples more positions on the unchanged moving-camera path.',
                  'One paired run and two related reserved recordings do not establish performance on independent motion families.',
                  'Successful execution does not imply that broad coverage improves error or that historical fit goals are met.',
                  'Once examined, these reserved results become development evidence for later design choices.',
              ]}
    write_json(output / 'verification.json', report)
    print('STEP72_FINAL_COMPARISON_VERIFIED', flush=True)
    print(f'STEP72_RESERVED_RESULT narrow_mean_px={narrow:.6f} broad_mean_px={broad:.6f} '
          f'broad_minus_narrow_px={broad - narrow:.6f}', flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--device', required=True, choices=('cpu', 'cuda:0'))
    args = parser.parse_args()
    existed = (args.root / 'results/verification.json').exists() or (args.root / 'results/evaluation').exists()
    try:
        verify(args.root, args.device)
    except BaseException as error:
        output = args.root / 'results'
        if not existed and output.is_dir() and not (output / 'verification_failure.json').exists():
            try:
                write_json(output / 'verification_failure.json', {
                    'schema': 'dancemotion.step72.verification_failure.v1', 'status': 'STEP72_VERIFICATION_FAILED',
                    'success': False, 'exception_type': type(error).__name__, 'message': str(error),
                    'traceback': traceback.format_exc(), 'partial_outputs_preserved': True})
            except BaseException as secondary:
                print('STEP72_VERIFICATION_FAILURE_RECORD_UNAVAILABLE ' + str(secondary), flush=True)
        raise


if __name__ == '__main__':
    main()
