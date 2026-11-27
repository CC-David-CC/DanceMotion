"""Audit the actual Step69 return without importing Torch or executing a model.

This checks returned bytes and execution receipts. The two omitted intermediate
checkpoints cannot be numerically replayed here; their receipt hashes are checked
against every binding that was returned. Root's separate CPU work can add a real
checkpoint load and inference audit when Torch is available.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import stat
import statistics
from zipfile import ZipFile


ISSUED_SHA = '2320a82b907b44974e91ab4f75648c5bb518440605f4bcaae7fa16134c504b2e'
RETURN_SHA = '44dba8bd626bbcf6c5320bc9c87c4dc25f760776500f0767c491d477c7947ec9'
COMPLETE = 'IMAGE_OVERFIT_DIAGNOSTIC_COMPLETE'


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    with Path(path).open('rb') as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def strict(raw):
    def pairs(items):
        out = {}
        for key, value in items:
            require(key not in out, 'Duplicate JSON key: ' + key)
            out[key] = value
        return out

    def fail(value):
        raise ValueError('Nonfinite JSON constant: ' + value)

    def finite(value):
        if isinstance(value, float):
            require(math.isfinite(value), 'Nonfinite JSON value')
        elif isinstance(value, list):
            for item in value:
                finite(item)
        elif isinstance(value, dict):
            for item in value.values():
                finite(item)

    value = json.loads(raw, object_pairs_hook=pairs, parse_constant=fail)
    finite(value)
    return value


def read(path):
    return strict(Path(path).read_bytes())


def ordinary_name(name):
    path = PurePosixPath(name)
    require(isinstance(name, str) and name and '\\' not in name and '\0' not in name
            and not path.is_absolute() and str(path) == name
            and all(part not in ('', '.', '..') for part in path.parts), 'Unsafe archive path: ' + name)


def archive_bytes(path):
    with ZipFile(path) as archive:
        rows = archive.infolist()
        names = [row.filename for row in rows]
        require(len(names) == len(set(names)), 'Duplicate archive members')
        for row in rows:
            ordinary_name(row.filename)
            require(not row.is_dir() and stat.S_IFMT(row.external_attr >> 16) in (0, stat.S_IFREG),
                    'Nonordinary archive member: ' + row.filename)
        require(archive.testzip() is None, 'ZIP CRC failure')
        result = {name: archive.read(name) for name in names}
    return result, {'bytes': path.stat().st_size, 'sha256': sha(path), 'members': len(names),
                    'expanded_bytes': sum(len(value) for value in result.values())}


def source_literal(source, wanted):
    """Read literal declarations from the verified source without importing it."""
    env = {}

    def value(node):
        if isinstance(node, ast.Name):
            return env[node.id]
        if isinstance(node, ast.Dict):
            return {value(k): value(v) for k, v in zip(node.keys, node.values)}
        if isinstance(node, ast.List):
            return [value(x) for x in node.elts]
        if isinstance(node, ast.Tuple):
            return tuple(value(x) for x in node.elts)
        return ast.literal_eval(node)

    for statement in ast.parse(source).body:
        if isinstance(statement, ast.Assign) and len(statement.targets) == 1 and isinstance(statement.targets[0], ast.Name):
            try:
                env[statement.targets[0].id] = value(statement.value)
            except (KeyError, ValueError, TypeError):
                pass
    return env[wanted]


def same_float(left, right):
    return math.isclose(left, right, abs_tol=1e-11, rel_tol=1e-12)


def metrics(predicted, truth):
    distances = [math.hypot(x[0] - y[0], x[1] - y[1])
                 for pose, target in zip(predicted, truth) for x, y in zip(pose, target)]
    require(len(distances) == 640, 'Wrong complete-target metric denominator')
    ordered = sorted(distances)
    coordinate = (len(ordered) - 1) * .95
    lo, hi = math.floor(coordinate), math.ceil(coordinate)
    percentile = ordered[lo] + (ordered[hi] - ordered[lo]) * (coordinate - lo)
    return {'mean_error_px': statistics.mean(distances), 'median_error_px': statistics.median(distances),
            'p95_error_px': percentile, 'max_error_px': max(distances),
            'mean_squared_euclidean_error_px2': statistics.mean(x * x for x in distances)}


def prediction(root, filename, ids, step):
    record = read(root / 'results' / filename)
    require(record['schema'] == 'dancemotion.step69.predictions.v1' and record['step'] == step
            and record['normalization_width_px'] == 1280, 'Prediction contract changed: ' + filename)
    require([row['sample_id'] for row in record['rows']] == ids, 'Prediction identities changed: ' + filename)
    result = [row['pixel_xy'] for row in record['rows']]
    require(len(result) == 20 and all(len(pose) == 32 and all(len(x) == 2 for x in pose) for pose in result),
            'Prediction shape changed: ' + filename)
    return result


def audit(workspace):
    returned = workspace / 'upload/learning_step69_return.zip'
    issued = workspace / 'artifacts/DanceMotion-Step69-Image-Overfit.zip'
    extracted = workspace / 'work/step69_return'
    reconstructed = workspace / 'work/step69_return_reconstructed'
    payload, archive = archive_bytes(returned)
    original, issued_archive = archive_bytes(issued)
    require(archive['sha256'] == RETURN_SHA and issued_archive['sha256'] == ISSUED_SHA,
            'Different return or issued release')
    manifest = strict(payload['return_manifest.json'])
    require(manifest['schema'] == 'dancemotion.step69.return.v1' and manifest['status'] == COMPLETE
            and manifest['successful_execution'] is True, 'Unexpected return status')
    require(set(payload) == set(manifest['files']) | {'return_manifest.json'}, 'Return member inventory changed')
    for name, expected in manifest['files'].items():
        require(digest(payload[name]) == expected['sha256'] and len(payload[name]) == expected['bytes'],
                'Returned payload binding differs: ' + name)
        require((extracted / name).is_file() and (extracted / name).read_bytes() == payload[name]
                and (reconstructed / name).read_bytes() == payload[name], 'Local audit copy differs: ' + name)
    package_manifest = strict(original['SHA256SUMS.json'])
    require(set(original) == set(package_manifest) | {'SHA256SUMS.json'}, 'Issued package manifest inventory differs')
    for name, expected in package_manifest.items():
        require(digest(original[name]) == expected, 'Issued package payload hash differs: ' + name)
    require(manifest['package_manifest_sha256'] == digest(original['SHA256SUMS.json']), 'Return package manifest changed')
    returned_package, original_references = [], []
    for name, raw in original.items():
        require((reconstructed / name).read_bytes() == raw, 'Reconstructed original differs: ' + name)
        if name in payload:
            require(payload[name] == raw, 'Returned original file differs from issued release: ' + name)
            returned_package.append(name)
        else:
            expected = manifest['omitted_files'][name]
            require(digest(raw) == expected['sha256'] and len(raw) == expected['bytes'], 'Omitted input binding differs: ' + name)
            original_references.append(name)
    require(len(original) == 58 and len(returned_package) == 34 and len(original_references) == 24,
            'Unexpected package/omission counts')
    omissions = set(manifest['omitted_files'])
    missing_checkpoints = {'results/midpoint.pt', 'results/reference_next.pt'}
    require(omissions == set(original_references) | missing_checkpoints, 'Unexpected omitted data')
    require(all(not (extracted / name).exists() and not (reconstructed / name).exists() for name in missing_checkpoints),
            'An omitted checkpoint was silently substituted')

    json_count = jsonl_rows = 0
    for name, raw in payload.items():
        if name.endswith('.json'):
            strict(raw); json_count += 1
        elif name.endswith('.jsonl'):
            for line in raw.decode().splitlines():
                strict(line); jsonl_rows += 1

    results = reconstructed / 'results'
    run = read(results / 'run_report.json')
    first, resumed = [read(results / (phase + '_report.json')) for phase in ('first', 'resume')]
    recovery = read(results / 'resume_check.json')
    verify = read(results / 'verification.json')
    environment = read(results / 'environment.json')
    experiment = read(reconstructed / 'input/experiment.json')
    targets = read(reconstructed / 'input/targets.json')
    ids = [row['sample_id'] for row in targets['rows']]
    require(run['status'] == COMPLETE and run['fit_goal_met'] is False and verify['fit_goal_met'] is False,
            'An unsuccessful fit was promoted')
    require(run['verification'] == verify and run['environment'] == environment, 'Report duplicates differ')
    require(run['all_bound_files_unchanged'] is True
            and run['immutable_before'] == run['immutable_after'] == {
                'manifest_sha256': digest(original['SHA256SUMS.json']), 'files_sha256': package_manifest},
            'Immutable package receipts differ from the issued bytes')
    require(run['validation_file'] == {'path': 'validation.json', 'sha256': digest(original['validation.json'])},
            'Release validation binding differs')
    input_files = {name.removeprefix('input/'): digest(raw) for name, raw in original.items() if name.startswith('input/')}
    bound_inputs = {'files_sha256': input_files, 'digest': digest(encoded(input_files))}
    bound_code = {name: digest(original[name]) for name in ('dm69_model.py', 'dm69_train.py', 'dm69_data.py')}
    for record in (first, resumed, recovery, verify):
        require(record['input_bindings'] == bound_inputs and record['implementation_sha256'] == bound_code,
                'Training/verification input or code receipt differs')
    expected_config = source_literal(original['dm69_train.py'].decode(), 'FIXED_CONFIG')
    expected_model = source_literal(original['dm69_model.py'].decode(), 'MODEL_SPEC')
    require(first['config'] == resumed['config'] == expected_config, 'Optimization configuration changed')
    require(first['model_spec'] == resumed['model_spec'] == verify['model_spec'] == expected_model,
            'Model specification changed')
    for key in ('seed', 'input_size', 'source_size', 'steps', 'midpoint_step', 'learning_rate'):
        require(expected_config[key] == experiment[key], 'Configuration differs from frozen experiment: ' + key)
    require(first['status'] == 'STEP69_FIRST_PHASE_COMPLETE' and resumed['status'] == 'STEP69_RESUMED_PHASE_COMPLETE'
            and recovery['status'] == 'STEP69_CHECKPOINT_RESUME_VERIFIED'
            and verify['status'] == 'STEP69_FINAL_CHECKPOINT_VERIFIED', 'Missing completed phase')
    require(environment['status'] == 'STEP69_ENVIRONMENT_READY' and environment['ready'] is True
            and environment['blocked_reasons'] == [] and environment['requested_device'] == 'cuda:0',
            'Execution environment was not ready for the requested device')

    runtimes = [first['runtime'], resumed['runtime'], verify['runtime']]
    require(read(results / 'first_runtime.json') == runtimes[0]
            and read(results / 'resume_runtime.json') == runtimes[1], 'Separate runtime receipts differ')
    require(len({x['pid'] for x in runtimes}) == 3, 'Worker process identities were reused')
    require(all({k: v for k, v in runtime.items() if k != 'pid'}
                == {k: v for k, v in runtimes[0].items() if k != 'pid'} for runtime in runtimes),
            'Worker environments differ')
    runtime = runtimes[0]
    require(runtime['python_executable'] == environment['python']['executable']
            and runtime['python_version'].startswith(environment['python']['version'] + ' ')
            and runtime['torch_version'] == environment['packages']['torch']
            and runtime['numpy_version'] == environment['packages']['numpy']
            and runtime['pillow_version'] == environment['packages']['PIL']
            and runtime['cuda_build'] == environment['torch_cuda_build'], 'Probe and worker versions differ')
    require(runtime['gpu'] == {key: environment['device'][key]
                              for key in ('name', 'total_memory_bytes', 'compute_capability')},
            'Probe and worker GPUs differ')
    require(runtime['deterministic_algorithms'] is True and runtime['cudnn_deterministic'] is True
            and runtime['cudnn_benchmark'] is False and runtime['cudnn_allow_tf32'] is False
            and runtime['mixed_precision'] is False and runtime['torch_compile'] is False,
            'Declared numerical execution controls differ')

    native_root = '/home/dflanag3/Projects/DanceMotion/runs/step69'
    commands = run['commands']
    require(len(commands) == 3 and run['requested_device'] == 'cuda:0', 'Unexpected child inventory')
    curve_records = {}
    for i, (phase, script) in enumerate((('first', 'dm69_train.py'), ('resume', 'dm69_train.py'),
                                        ('verification', 'dm69_verify.py'))):
        receipt = read(results / (phase + '.process.json'))
        expected = [runtime['python_executable'], '-B', native_root + '/' + script,
                    '--input', native_root + '/input', '--output', native_root + '/results', '--device', 'cuda:0']
        if phase != 'verification':
            expected += ['--phase', phase]
        require(receipt == commands[i] and receipt['command'] == expected, 'Command/receipt mismatch: ' + phase)
        require(receipt['child_started'] is True and receipt['child_exit_observed'] is True
                and receipt['returncode'] == 0 and receipt['error_type'] is None and receipt['cleanup_error'] is None
                and receipt['deadline_seconds'] == 5400 and 0 < receipt['elapsed_seconds'] < 5400,
                'A successful child exit was not consistently recorded: ' + phase)
        log = (results / (phase + '.log')).read_text()
        if phase in ('first', 'resume'):
            curve = [strict(line) for line in (results / ('curve_' + phase + '.jsonl')).read_text().splitlines()]
            expected_steps = [0, 1, *range(100, 1001, 100)] if phase == 'first' else [1000, 1001, *range(1100, 2001, 100)]
            require([row['step'] for row in curve] == expected_steps, 'Curve sampling/update sequence differs: ' + phase)
            lines = re.findall(r'STEP69_FIT phase=(first|resume) step=(\d+)/2000 mean_px=([\d.]+) max_px=([\d.]+)', log)
            require(len(lines) == len(curve), 'Curve and terminal log length differ')
            for line, row in zip(lines, curve):
                require(line[0] == phase and int(line[1]) == row['step']
                        and abs(float(line[2]) - row['mean_pixel_error']) <= 0.500001e-6
                        and abs(float(line[3]) - row['max_pixel_error']) <= 0.500001e-6,
                        'Curve and rounded terminal metrics differ')
            expected_end = 'STEP69_FIRST_PHASE_COMPLETE' if phase == 'first' else 'STEP69_RESUMED_PHASE_COMPLETE'
            require(log.rstrip().endswith(expected_end), 'Missing successful terminal phase marker')
            if phase == 'resume':
                require(log.count('STEP69_CHECKPOINT_RESUME_VERIFIED') == 1, 'Resume marker missing or duplicated')
            curve_records[phase] = curve
        else:
            require('STEP69_FINAL_CHECKPOINT_VERIFIED\nSTEP69_FIT_GOAL_NOT_MET\n' in log
                    and 'STEP69_FIT_GOAL_MET\n' not in log, 'Final log promoted the missed criterion')
    require(first['trajectory_updates'] == resumed['trajectory_updates'] == 1000
            and first['actual_optimizer_updates'] == 1001 and resumed['actual_optimizer_updates'] == 1000
            and first['extra_reference_updates'] == 1 and resumed['extra_reference_updates'] == 0
            and verify['trajectory_updates'] == 2000 and verify['actual_optimizer_updates_across_workers'] == 2001
            and verify['extra_recovery_control_updates'] == 1, 'Update accounting changed')
    first_check = first['first_update_checks']
    require(first_check['finite_nonzero_gradient'] is True and first_check['gradient_l2_norm'] > 0
            and len(first_check['changed_parameter_tensors']) == 14
            and same_float(first_check['gradient_l2_norm'], curve_records['first'][1]['gradient_l2_norm']),
            'Initial gradient/update evidence differs')

    output_matches, output_referenced = [], []
    for name, expected in run['output_sha256'].items():
        if 'results/' + name in payload:
            require(digest(payload['results/' + name]) == expected, 'Output hash differs: ' + name)
            output_matches.append(name)
        else:
            require('results/' + name in missing_checkpoints
                    and manifest['omitted_files']['results/' + name]['sha256'] == expected,
                    'Unexpected unreturned output: ' + name)
            output_referenced.append(name)
    actual_results = {name.removeprefix('results/') for name in payload if name.startswith('results/')}
    require(set(run['output_sha256']) == (actual_results - {'run_report.json'})
            | {'midpoint.pt', 'reference_next.pt'}, 'Output hash inventory differs')
    for phase in (first, resumed):
        for checkpoint in phase['checkpoints']:
            name = 'results/' + checkpoint['path']
            record = manifest['files'].get(name, manifest['omitted_files'].get(name))
            require(record['sha256'] == checkpoint['sha256'] and record['bytes'] == checkpoint['bytes'],
                    'Checkpoint receipt and return binding differ')
    require(recovery['checkpoint_producer_pid'] == runtimes[0]['pid']
            and recovery['resume_process_pid'] == runtimes[1]['pid']
            and recovery['environment_match'] is True
            and recovery['saved_update'] == 1000 and recovery['repeated_update'] == 1001,
            'Checkpoint process/step lineage differs')
    require(recovery['midpoint_sha256'] == manifest['omitted_files']['results/midpoint.pt']['sha256']
            and recovery['reference_next_sha256'] == manifest['omitted_files']['results/reference_next.pt']['sha256']
            and resumed['resume_check_sha256'] == sha(results / 'resume_check.json'), 'Recovery artifact binding differs')
    comparisons = [*recovery['loaded_state'].values(), *recovery['next_update'].values(),
                   *verify['checkpoint_readback'].values()]
    require(len(comparisons) == 11 and all(c['all_values_within_tolerance'] is True
            and c['atol'] == 1e-7 and c['rtol'] == 1e-6
            and c['max_absolute_tensor_difference'] == 0.0 for c in comparisons),
            'Returned checkpoint comparisons were not exact zeros within the frozen tolerance')
    for stage in ('loaded_state', 'next_update'):
        require(recovery[stage]['model']['tensor_elements'] == 2026920
                and recovery[stage]['optimizer']['tensor_elements'] == 4053854
                and recovery[stage]['prediction']['tensor_elements'] == 1280,
                'Numerical comparison denominator changed')
    final_checkpoint = results / 'final.pt'
    final_sha = sha(final_checkpoint)
    require(final_sha == verify['final_checkpoint_sha256'] == run['final_checkpoint_sha256'], 'Final checkpoint detached')
    require(verify['final_prediction_json_sha256'] == sha(results / 'predictions.json')
            and verify['maximum_saved_prediction_difference_px'] == 0.0, 'Final prediction readback receipt differs')
    with ZipFile(final_checkpoint) as checkpoint_zip:
        require(checkpoint_zip.testzip() is None, 'Final Torch checkpoint container has a CRC failure')
        checkpoint_members = checkpoint_zip.namelist()
        require(len(checkpoint_members) == len(set(checkpoint_members))
                and 'archive/data.pkl' in checkpoint_members and 'archive/version' in checkpoint_members,
                'Unexpected Torch checkpoint container layout')

    truth = [row['pixel_xy'] for row in targets['rows']]
    phase_metrics = {}
    for filename, step, destination in (('initial_predictions.json', 0, 'initial'),
                                        ('midpoint_predictions.json', 1000, 'midpoint'),
                                        ('reference_next_predictions.json', 1001, 'reference_next'),
                                        ('predictions.json', 2000, 'final')):
        phase_metrics[destination] = metrics(prediction(reconstructed, filename, ids, step), truth)
    aliases = {'mean_error_px': 'mean_pixel_error', 'median_error_px': 'median_pixel_error',
               'p95_error_px': 'p95_pixel_error', 'max_error_px': 'max_pixel_error'}
    for computed, published in ((phase_metrics['initial'], first['initial_fit_metrics']),
                                (phase_metrics['midpoint'], first['midpoint_fit_metrics']),
                                (phase_metrics['final'], resumed['final_fit_metrics']),
                                (phase_metrics['midpoint'], curve_records['resume'][0]),
                                (phase_metrics['reference_next'], curve_records['resume'][1]),
                                (phase_metrics['final'], curve_records['resume'][-1])):
        require(all(same_float(computed[a], published[b]) for a, b in aliases.items()), 'Saved predictions and worker/curve metrics differ')
    require(all(same_float(value, verify['fit_metrics'][key]) for key, value in phase_metrics['final'].items()),
            'Fresh independent Python metric calculation differs')
    criteria = experiment['fit_criteria']
    require(verify['fit_criteria'] == criteria == {'mean_error_px_at_most': 2.0, 'max_error_px_at_most': 8.0},
            'Fit threshold was changed')
    require(phase_metrics['final']['mean_error_px'] <= 2 and phase_metrics['final']['max_error_px'] > 8,
            'The reported reason for the unsuccessful fit differs')
    source_status = {'source_family_count': 1, 'split_assignment': 'unassigned', 'training_approved': False}
    require(experiment['source_dataset_status'] == verify['source_dataset_status'] == source_status
            and run['dataset_split_assignment'] == 'unassigned'
            and run['source_training_approval_changed'] is False
            and run['independent_generalization_test'] is False and verify['independent_evaluation_performed'] is False
            and verify['source_promoted_to_training_dataset'] is False and verify['visibility_used_as_joint_mask'] is False,
            'Experimental scope or source status was promoted')
    require((verify['sample_count'], verify['joint_observations'], verify['world_samples'], verify['source_episodes'])
            == (20, 640, 4, 2), 'Data denominator changed')
    for phase in (first, resumed):
        require(same_float(phase['training_images_per_second_including_checks'],
                           20000 / phase['fit_seconds_including_checks']), 'Training throughput arithmetic differs')
        require(0 < phase['cuda_peak_allocated_bytes'] <= phase['cuda_peak_reserved_bytes']
                < runtime['gpu']['total_memory_bytes'], 'Invalid allocator-memory receipt')
    omitted_records = {name: manifest['omitted_files'][name] for name in sorted(missing_checkpoints)}
    report = {
        'schema': 'dancemotion.step69.actual_return_handoff_audit.v1',
        'status': 'STEP69_RETURN_HANDOFF_AND_METRIC_RECEIPTS_VERIFIED',
        'findings': [], 'archive': archive, 'issued_archive': issued_archive,
        'audit_script_sha256': sha(Path(__file__)),
        'counts': {'return_payload_hashes_checked': len(manifest['files']),
                   'issued_package_files_checked': len(original), 'returned_package_files_byte_exact': len(returned_package),
                   'omitted_original_inputs_recovered_byte_exact_from_issued_zip': len(original_references),
                   'input_bindings_checked': len(input_files), 'implementation_bindings_checked': len(bound_code),
                   'returned_output_hashes_checked': len(output_matches), 'omitted_output_hash_receipts_only': len(output_referenced),
                   'strict_json_documents': json_count, 'strict_jsonl_rows': jsonl_rows,
                   'owned_child_command_exit_receipts': len(commands),
                   'checkpoint_comparison_records_with_zero_reported_difference': len(comparisons),
                   'saved_prediction_sets_independently_rescored': len(phase_metrics)},
        'runtime': runtime,
        'processes': [{'phase': phase, 'pid': runtime_row['pid'], 'receipt_elapsed_seconds': receipt['elapsed_seconds'],
                       'successful_exit_observed_in_returned_receipt': True}
                      for phase, runtime_row, receipt in zip(('first', 'resume', 'verification'), runtimes, commands)],
        'input_binding_digest': bound_inputs['digest'], 'package_manifest_sha256': manifest['package_manifest_sha256'],
        'final_checkpoint': {'bytes': final_checkpoint.stat().st_size, 'sha256': final_sha,
                             'internal_zip_crc_verified': True, 'internal_zip_members': len(checkpoint_members),
                             'torch_load_or_tensor_inference_executed_by_this_audit': False},
        'checkpoint_recovery': {'returned_state_difference_max': max(c['max_absolute_tensor_difference'] for c in comparisons),
                                'returned_saved_prediction_pixel_difference_max': verify['maximum_saved_prediction_difference_px'],
                                'separate_process_ids_consistent': True,
                                'numerical_state_replay_by_this_audit': False,
                                'intermediate_checkpoint_bytes_unavailable': omitted_records},
        'metrics_from_actual_saved_predictions': phase_metrics,
        'fit_goal_met': False, 'fit_thresholds_unchanged': criteria,
        'fit_failure': {'mean_error_condition_passes': True, 'maximum_error_condition_passes': False,
                        'maximum_error_exceeds_limit_by_px': phase_metrics['final']['max_error_px'] - 8.0},
        'performance': {
            'driver_reported_seconds_before_review_and_return_packaging': run['elapsed_seconds'],
            'first_fit_seconds_including_checks': first['fit_seconds_including_checks'],
            'resumed_fit_seconds_including_checks': resumed['fit_seconds_including_checks'],
            'combined_fit_seconds_including_checks': first['fit_seconds_including_checks'] + resumed['fit_seconds_including_checks'],
            'first_images_per_second_including_checks': first['training_images_per_second_including_checks'],
            'resumed_images_per_second_including_checks': resumed['training_images_per_second_including_checks'],
            'fresh_final_inference_twenty_images_seconds': verify['fresh_process_inference_seconds_for_twenty_images'],
            'maximum_reported_torch_allocated_bytes': max(first['cuda_peak_allocated_bytes'], resumed['cuda_peak_allocated_bytes']),
            'maximum_reported_torch_reserved_bytes': max(first['cuda_peak_reserved_bytes'], resumed['cuda_peak_reserved_bytes']),
            'memory_scope': 'PyTorch allocator peaks in each worker; not total GPU device usage, driver/context, or other processes.',
        },
        'source_dataset_status': source_status,
        'preservation': {
            'all_issued_source_inputs_available_from_original_download': True,
            'native_midpoint_and_reference_states_absent_from_return': True,
            'local_run_payload_bytes_bound_by_return': sum(v['bytes'] for v in manifest['files'].values())
                                                       + sum(v['bytes'] for v in manifest['omitted_files'].values()),
            'recommended_archive_scope': 'Entire llm-60 run directory, including input, all checkpoint files, results, logs, review, code and SHA256SUMS.json.',
            'copy_destination_intent': 'A durable copy on codiserver before clearing llm-60; a remote path or small result ZIP alone is not that copy.',
        },
        'limits': [
            'Actual return and issued ZIP bytes were inspected; no new Torch or GPU computation occurred in this handoff audit.',
            'Returned successful exits and numerical comparison reports are internally bound evidence, not independently rerun optimizer steps.',
            'The omitted midpoint/reference checkpoints cannot be reconstructed from their hashes or from final.pt alone.',
            'Independent CPU model loading/inference, if performed by another audit, must be reported separately with its actual versions and results.',
            'A completed diagnostic with fit_goal_met=false remains a failed fit criterion; no generalization or training-data promotion follows.',
        ],
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent / 'audit.json')
    args = parser.parse_args()
    report = audit(args.workspace.resolve())
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'status': report['status'], 'counts': report['counts'],
                      'final_metrics': report['metrics_from_actual_saved_predictions']['final'],
                      'performance': report['performance'], 'report': str(args.output),
                      'report_sha256': sha(args.output)}, indent=2))


if __name__ == '__main__':
    main()
