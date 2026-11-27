"""Audit the actual Step70 return as data; do not load or execute Torch code.

Uses the previously issued local archiver implementation. This verifies archive
integrity, exact source bytes, native receipts and report associations. Numerical
model inference and independent metric recomputation are separate checks.
"""
from pathlib import Path
from zipfile import ZipFile
import hashlib
import io
import json
import math
import sys

ROOT = Path(__file__).resolve().parents[2]
RETURN = ROOT / 'upload/step70_full.zip'
ISSUED = ROOT / 'artifacts/DanceMotion-Step70-Paired-Learning-Rate.zip'
TRUSTED = ROOT / 'work/step70_package'
OUTPUT = Path(__file__).resolve().parent
EXPECTED_ISSUED_SHA = 'cab52a5aa180114ae35c618c271a58e4695f2908565e09deca8b5364dc1046b4'


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def file_digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def strict_json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            assert key not in result, ('duplicate JSON key', key)
            result[key] = value
        return result

    def bad(value):
        raise AssertionError('Nonfinite JSON constant: ' + value)

    def finite(value):
        if isinstance(value, float):
            assert math.isfinite(value)
        elif isinstance(value, dict):
            for item in value.values():
                finite(item)
        elif isinstance(value, list):
            for item in value:
                finite(item)

    value = json.loads(raw, object_pairs_hook=pairs, parse_constant=bad)
    finite(value)
    return value


def require_true(value):
    assert value is True


def exact_receipt(receipt):
    assert receipt['all_values_within_tolerance'] is True
    assert receipt['max_absolute_tensor_difference'] == 0.0


def main():
    assert file_digest(ISSUED) == EXPECTED_ISSUED_SHA
    sys.path.insert(0, str(TRUSTED))
    from archive_run import verify_archive
    archive_receipt = verify_archive(RETURN)
    assert archive_receipt['status'] == 'FULL_RUN_ARCHIVE_VERIFIED'
    assert archive_receipt['run_basename'] == 'step70'
    with ZipFile(RETURN) as returned, ZipFile(ISSUED) as issued:
        assert issued.testzip() is None
        issued_names = set(issued.namelist())
        assert len(issued_names) == len(issued.infolist()) == 117
        prefix = 'step70/'
        manifest = strict_json(returned.read('archive_manifest.json'))
        returned_files = set(manifest['files'])
        paths = {name: prefix + name for name in issued_names}
        immutable = {}
        for name, remote in sorted(paths.items()):
            assert remote in returned_files
            before, after = issued.read(name), returned.read(remote)
            assert before == after, ('issued source bytes changed', name)
            immutable[name] = digest(after)
        source_manifest = strict_json(issued.read('SHA256SUMS.json'))
        assert issued_names == set(source_manifest) | {'SHA256SUMS.json'}
        assert {k: immutable[k] for k in source_manifest} == source_manifest
        assert file_digest(TRUSTED / 'archive_run.py') == immutable['archive_run.py']

        def read(relative):
            return strict_json(returned.read(prefix + relative))

        parsed_json_count = 0
        parsed_jsonl_rows = 0
        for name in sorted(returned_files):
            if name.endswith('.json'):
                strict_json(returned.read(name))
                parsed_json_count += 1
            elif name.endswith('.jsonl'):
                for line in returned.read(name).splitlines():
                    strict_json(line)
                    parsed_jsonl_rows += 1

        run = read('results/run_report.json')
        verification = read('results/verification.json')
        experiment = read('experiment.json')
        assert run['status'] == 'PAIRED_LEARNING_RATE_DIAGNOSTIC_COMPLETE'
        assert verification['status'] == 'STEP70_PAIRED_CHECKPOINTS_VERIFIED'
        assert run['verification'] == verification
        assert run['immutable_before'] == run['immutable_after'] == {
            'manifest_sha256': immutable['SHA256SUMS.json'],
            'files_sha256': source_manifest,
        }
        require_true(run['all_bound_files_unchanged'])
        require_true(verification['common_start_verified'])
        require_true(verification['strict_runtime_match'])
        assert run['winner_selected'] is False
        assert run['source_step69_fit_goal_met'] is False
        assert run['independent_generalization_test'] is False
        assert run['source_training_approval_changed'] is False
        assert run['dataset_split_assignment'] == 'unassigned'
        assert run['requested_device'] == 'cuda:0'
        assert experiment['starting_step'] == 2000
        assert experiment['additional_updates'] == 2000
        assert experiment['final_step'] == 4000
        assert experiment['fit_criteria'] == {'mean_error_px_at_most': 2.0, 'max_error_px_at_most': 8.0}
        assert experiment['source_family_count'] == 1
        assert experiment['branches'] == [
            {'name': 'control', 'learning_rate': .001},
            {'name': 'lower_lr', 'learning_rate': .0001},
        ]
        assert verification['experiment'] == experiment
        assert verification['source_step69_fit_goal_met'] is False
        assert verification['source_training_approval_changed'] is False
        assert verification['independent_generalization_test'] is False
        assert verification['source_family_count'] == 1
        for key in ('original_checkpoint_and_inputs_unchanged', 'camera_groups_used_only_for_evaluation',
                    'learning_rate_is_only_between_branch_intervention',
                    'no_automatic_budget_extension_or_checkpoint_selection'):
            require_true(verification[key])
        assert verification['solved_affine_diagnostic_head_used_as_start'] is False

        actual_result_paths = {n.removeprefix(prefix + 'results/') for n in returned_files
                               if n.startswith(prefix + 'results/')}
        assert actual_result_paths == set(run['output_sha256']) | {'run_report.json'}
        for relative, expected in run['output_sha256'].items():
            assert digest(returned.read(prefix + 'results/' + relative)) == expected
        assert returned_files == {prefix + n for n in issued_names} | {
            prefix + 'results/' + n for n in actual_result_paths
        }, 'Unexplained returned file inventory'
        assert run['validation_file'] == {'path': 'validation.json', 'sha256': immutable['validation.json']}
        assert run['environment'] == read('results/environment.json')
        environment = run['environment']
        require_true(environment['ready'])
        assert environment['status'] == 'STEP70_ENVIRONMENT_READY'
        assert environment['blocked_reasons'] == []
        assert environment['requested_device'] == 'cuda:0'

        bindings = verification['bindings']
        assert bindings['experiment_sha256'] == immutable['experiment.json']
        assert bindings['source_checkpoint_sha256'] == immutable['reference/results/final.pt']
        assert bindings['source_predictions_sha256'] == immutable['reference/results/predictions.json']
        assert bindings['source_verification_sha256'] == immutable['reference/results/verification.json']
        for name, expected in bindings['reference_implementation_sha256'].items():
            assert immutable['reference/' + name] == expected
        for name, expected in bindings['step70_implementation_sha256'].items():
            assert immutable[name] == expected
        input_hashes = {name.removeprefix('reference/input/'): value for name, value in immutable.items()
                        if name.startswith('reference/input/')}
        assert input_hashes == bindings['reference_inputs']['files_sha256']
        assert digest(json.dumps(input_hashes, sort_keys=True, separators=(',', ':')).encode()) == bindings['reference_inputs']['digest']
        assert len(input_hashes) == 30
        old_verification = read('reference/results/verification.json')
        assert old_verification['fit_goal_met'] is False
        assert old_verification['final_checkpoint_sha256'] == bindings['source_checkpoint_sha256']
        assert old_verification['final_prediction_json_sha256'] == bindings['source_predictions_sha256']
        source_prediction = read('reference/results/predictions.json')
        source_pixels = [row['pixel_xy'] for row in source_prediction['rows']]
        source_ids = [row['sample_id'] for row in source_prediction['rows']]

        runtime_keys = ('python_executable', 'python_version', 'torch_version', 'numpy_version',
                        'pillow_version', 'device', 'cuda_build', 'cudnn_version',
                        'deterministic_algorithms', 'cudnn_benchmark', 'cudnn_deterministic',
                        'cudnn_allow_tf32', 'float32_matmul_precision', 'CUBLAS_WORKSPACE_CONFIG',
                        'CUDA_VISIBLE_DEVICES', 'intraop_threads', 'interop_threads',
                        'mixed_precision', 'torch_compile', 'gpu')
        reports, checkpoint_checks, curve_summaries, performance = {}, {}, {}, {}
        assert len(run['commands']) == 3
        for i, name in enumerate(('control', 'lower_lr', 'verification')):
            command = run['commands'][i]
            assert command == read('results/' + name + '.process.json')
            require_true(command['child_started'])
            require_true(command['child_exit_observed'])
            assert command['returncode'] == 0 and command['cleanup_error'] is None
            assert command['error_type'] is None
            assert command['log'] == 'results/' + name + '.log'
            assert 0 < command['elapsed_seconds'] < command['deadline_seconds']
            assert command['command'][0] == environment['python']['executable']
            assert command['command'][-2:] == ['--device', 'cuda:0']
            log = returned.read(prefix + command['log']).decode('utf-8')
            assert 'Traceback' not in log
            if name == 'verification':
                assert 'STEP70_PAIRED_CHECKPOINTS_VERIFIED' in log
                assert 'STEP70_BRANCH_CHECKPOINT_VERIFIED control' in log
                assert 'STEP70_BRANCH_CHECKPOINT_VERIFIED lower_lr' in log
                continue
            branch = name
            assert command['command'][-4:-2] == ['--branch', branch]
            report = read('results/' + branch + '/report.json')
            reports[branch] = report
            assert run['branch_reports'][branch] == report
            assert report['status'] == 'STEP70_BRANCH_COMPLETE'
            assert report['branch'] == branch
            assert report['runtime'] == read('results/' + branch + '/runtime.json')
            assert report['runtime'] == verification['branches'][branch]['runtime']
            assert report['bindings'] == bindings
            assert report['tensor_bindings'] == verification['tensor_bindings']
            assert report['experiment'] == experiment
            assert report['learning_rate'] == (0.001 if branch == 'control' else 0.0001)
            assert (report['starting_step'], report['additional_updates'], report['final_step'],
                    report['actual_optimizer_updates']) == (2000, 2000, 4000, 2000)
            require_true(report['all_bound_files_unchanged'])
            require_true(report['decoded_tensors_unchanged'])
            assert report['source_step69_fit_goal_met'] is False
            assert report['independent_generalization_test'] is False
            for key in ('model_matches_source_exactly', 'adam_matches_source_before_rate_exactly',
                        'only_learning_rate_changed'):
                exact_receipt(report['initial_state'][key])
                assert report['initial_state'][key]['atol'] == report['initial_state'][key]['rtol'] == 0.0
            require_true(report['initial_state']['cpu_rng_restored'])
            require_true(report['initial_state']['source_cuda_rng_applied'])
            first = report['first_update_checks']
            require_true(first['finite_nonzero_gradient'])
            assert first['gradient_l2_norm'] > 0.0 and len(first['changed_parameter_tensors']) == 14
            comparison = report['source_prediction_comparison']
            for key in ('maximum_absolute_coordinate_difference_px',
                        'maximum_joint_euclidean_difference_px', 'mean_joint_euclidean_difference_px'):
                assert comparison[key] == 0.0

            start = read('results/' + branch + '/start_predictions.json')
            assert digest(returned.read(prefix + 'results/' + branch + '/start_predictions.json')) == report['start_predictions_sha256']
            assert start['step'] == 2000 and start['additional_updates_completed'] == 0
            assert [row['sample_id'] for row in start['rows']] == source_ids
            assert [row['pixel_xy'] for row in start['rows']] == source_pixels
            prediction = read('results/' + branch + '/predictions.json')
            assert digest(returned.read(prefix + 'results/' + branch + '/predictions.json')) == report['predictions_sha256']
            assert prediction['step'] == 4000 and prediction['additional_updates_completed'] == 2000
            assert [row['sample_id'] for row in prediction['rows']] == source_ids
            for value in (start, prediction):
                assert value['source_checkpoint_sha256'] == bindings['source_checkpoint_sha256']
                assert value['branch'] == branch
                assert value['starting_step'] == 2000 and value['normalization_width_px'] == 1280

            checkpoint_raw = returned.read(prefix + 'results/' + branch + '/final.pt')
            checkpoint_hash = digest(checkpoint_raw)
            assert report['final_checkpoint'] == {'path': 'final.pt', 'sha256': checkpoint_hash,
                                                  'bytes': len(checkpoint_raw), 'step': 4000}
            assert run['final_checkpoint_sha256'][branch] == checkpoint_hash
            final_verification = verification['branches'][branch]
            assert final_verification['final_checkpoint_sha256'] == checkpoint_hash
            for key in ('fit_metrics', 'fit_goal_met', 'grouped_metrics', 'above_8px_count', 'within_camera_response'):
                assert report[key] == final_verification[key]
            assert report['fit_goal_met'] == run['fit_goal_met'][branch]
            assert final_verification['fresh_checkpoint_fit_goal_met'] == report['fit_goal_met']
            assert final_verification['fresh_checkpoint_fit_metrics'] == final_verification['fit_metrics']
            for key in ('maximum_saved_prediction_difference_px', 'maximum_start_prediction_difference_px'):
                assert final_verification[key] == 0.0
            for comparison in final_verification['checkpoint_readback'].values():
                exact_receipt(comparison)
            with ZipFile(io.BytesIO(checkpoint_raw)) as native_zip:
                assert native_zip.testzip() is None
                assert len(set(native_zip.namelist())) == len(native_zip.namelist())
                checkpoint_checks[branch] = {'sha256': checkpoint_hash, 'bytes': len(checkpoint_raw),
                    'internal_zip_members': len(native_zip.infolist()), 'internal_crc_passed': True,
                    'pickle_deserialized': False, 'model_inference_performed_by_this_audit': False,
                    'native_numerical_readback_receipts': final_verification['checkpoint_readback']}

            curve = [strict_json(line) for line in returned.read(prefix + 'results/' + branch + '/curve.jsonl').splitlines()]
            expected_steps = [2000, 2001, *range(2100, 4001, 100)]
            assert [row['step'] for row in curve] == expected_steps
            assert [row['additional_updates_completed'] for row in curve] == [step-2000 for step in expected_steps]
            assert all(row['joint_observations'] == 640 for row in curve)
            assert all(curve[i+1]['elapsed_seconds_in_worker'] > curve[i]['elapsed_seconds_in_worker'] for i in range(len(curve)-1))
            for point, expected in ((curve[0], verification['baseline']), (curve[-1], final_verification)):
                for key in ('mean_error_px', 'max_error_px', 'median_error_px', 'p95_error_px', 'mean_squared_euclidean_error_px2'):
                    assert point[key] == expected['fit_metrics'][key]
                assert point['above_8px_count'] == expected['above_8px_count']
            expected_logs = [f"STEP70_FIT branch={branch} step={row['step']}/4000 mean_px={row['mean_error_px']:.6f} max_px={row['max_error_px']:.6f} above_8px={row['above_8px_count']}" for row in curve]
            observed_logs = [line for line in log.splitlines() if line.startswith('STEP70_FIT ')]
            assert observed_logs == expected_logs
            assert log.splitlines()[-1] == 'STEP70_BRANCH_COMPLETE ' + branch + ' fit_goal_met=' + str(report['fit_goal_met']).lower()
            curve_summaries[branch] = {'recorded_points': len(curve), 'optimizer_first_step': 2000,
                                      'optimizer_final_step': 4000,
                                      'maximum_sampled_mean_error': max(curve, key=lambda row: row['mean_error_px']),
                                      'final': curve[-1],
                                      'fit_goal_met_at_selected_final': report['fit_goal_met']}
            seconds = report['fit_seconds_including_checks']
            exposures_per_second = 2000 * 20 / seconds
            assert exposures_per_second == report['training_images_per_second_including_checks']
            performance[branch] = {'fit_seconds_including_checks': seconds,
                                  'worker_elapsed_seconds': report['elapsed_seconds_in_worker'],
                                  'owned_process_elapsed_seconds': command['elapsed_seconds'],
                                  'training_image_exposures_per_second_including_checks': exposures_per_second,
                                  **report['memory']}

        control, lower = reports['control'], reports['lower_lr']
        verifier_runtime = verification['verification_runtime']
        assert len({control['runtime']['pid'], lower['runtime']['pid'], verifier_runtime['pid']}) == 3
        for key in runtime_keys:
            assert control['runtime'][key] == lower['runtime'][key] == verifier_runtime[key], key
        assert control['initial_state']['adam_before_learning_rate_sha256'] == control['initial_state']['adam_after_learning_rate_sha256']
        assert lower['initial_state']['adam_before_learning_rate_sha256'] != lower['initial_state']['adam_after_learning_rate_sha256']
        for key in ('model_sha256', 'adam_before_learning_rate_sha256', 'active_rng_sha256',
                    'cpu_rng_restored', 'source_cuda_rng_applied'):
            assert control['initial_state'][key] == lower['initial_state'][key]
        assert control['tensor_bindings'] == lower['tensor_bindings']
        assert control['start_measurements'] == lower['start_measurements']
        for key in ('fit_metrics', 'fit_goal_met', 'grouped_metrics', 'above_8px_count', 'within_camera_response'):
            assert control['start_measurements'][key] == verification['baseline'][key]
        assert run['fit_goal_met'] == {'control': False, 'lower_lr': False}
        assert verification['baseline']['fit_goal_met'] is False

        summaries = {}
        for branch in ('baseline', 'control', 'lower_lr'):
            value = verification['baseline'] if branch == 'baseline' else verification['branches'][branch]
            summaries[branch] = {
                **{key: value['fit_metrics'][key] for key in
                   ('mean_error_px', 'median_error_px', 'p95_error_px', 'max_error_px', 'mean_squared_euclidean_error_px2')},
                'above_8px_count': value['above_8px_count'], 'fit_goal_met': value['fit_goal_met'],
                'grouped_metrics': value['grouped_metrics'],
                'response_gain_by_camera': {camera: item['response_gain'] for camera,item in value['within_camera_response'].items()},
            }
        record = {
            'schema': 'dancemotion.step70.return_handoff_audit.v1',
            'status': 'STEP70_FULL_RETURN_INTEGRITY_AND_PROVENANCE_VERIFIED',
            'scope': 'ZIP/source-byte/hash/strict-JSON audit and cross-check of native receipts. No returned code was executed; no Torch import, optimizer update, model inference, or independent metric recalculation was performed by this audit.',
            'archive': archive_receipt,
            'issued_package': {'path': str(ISSUED), 'bytes': ISSUED.stat().st_size,
                               'sha256': EXPECTED_ISSUED_SHA, 'payload_files': len(issued_names)},
            'all_issued_payload_files_present_and_byte_exact': True,
            'immutable_file_hashes': immutable,
            'reference_input_binding_count': len(input_hashes),
            'step70_output_files': len(actual_result_paths),
            'output_file_hashes_checked': len(run['output_sha256']),
            'run_report_self_hash_covered_by_full_archive_manifest': True,
            'unexplained_extra_files': [], 'omitted_step70_run_files': [],
            'all_three_model_checkpoints_present': [
                'reference/results/final.pt', 'results/control/final.pt', 'results/lower_lr/final.pt'],
            'original_step69_midpoint_and_reference_next_not_in_issued_reference': True,
            'original_step69_missing_intermediate_checkpoints_recovered_by_this_return': False,
            'strict_json_files_parsed': parsed_json_count,
            'strict_jsonl_rows_parsed': parsed_jsonl_rows,
            'observed_successful_owned_children': run['commands'],
            'distinct_native_worker_and_verifier_pids': [control['runtime']['pid'], lower['runtime']['pid'], verifier_runtime['pid']],
            'matched_runtime_keys': list(runtime_keys),
            'runtime': {key: verifier_runtime[key] for key in runtime_keys},
            'recorded_exact_common_model_adam_rng_start': True,
            'recorded_only_learning_rate_intervention': True,
            'actual_starting_prediction_json_matches_source_exactly': True,
            'native_checkpoint_integrity': checkpoint_checks,
            'fit_outcomes': summaries,
            'fixed_budget_curve_checks': curve_summaries,
            'performance': {
                'elapsed_seconds_before_full_archive': run['elapsed_seconds_before_full_archive'],
                'total_fit_seconds_including_checks': sum(p['fit_seconds_including_checks'] for p in performance.values()),
                'branches': performance,
                'memory_scope': 'PyTorch allocator peaks only; excludes CUDA context, parent dependency probe, and other processes. Timing excludes final full-archive creation and network transfer.'},
            'source_step69_fit_goal_met': False,
            'independent_generalization_test': False,
            'source_family_count': 1,
            'split_assignment': 'unassigned',
            'source_training_approval_changed': False,
            'winner_selected_by_runner': False,
            'experiment_integrity_issues': [],
            'script_sha256': file_digest(Path(__file__)),
        }
    with (OUTPUT / 'audit.json').open('x', encoding='utf-8') as stream:
        json.dump(record, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'status': record['status'], 'immutable_files':len(immutable),
                      'run_output_files':len(actual_result_paths), 'json_files':parsed_json_count,
                      'jsonl_rows':parsed_jsonl_rows,'native_pids':record['distinct_native_worker_and_verifier_pids'],
                      'total_fit_seconds': record['performance']['total_fit_seconds_including_checks'],
                      'audit_sha256':file_digest(OUTPUT / 'audit.json')},indent=2))


if __name__ == '__main__':
    main()
