"""Independent, read-only audit of the supplied Step66 return packet.

The audit verifies supplied bytes, provenance, complete canonical streams and
sampled telemetry structure. It reproduces pure plan/qualification/lineage
aggregation using the exact released code. It neither imports MuJoCo nor
pretends that review subsets are the omitted dense native scoring streams.
"""
from __future__ import annotations

import collections
import copy
import gzip
import hashlib
import importlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import re
import stat
import sys
import traceback
from zipfile import ZipFile


sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
UPLOAD = ROOT / 'upload/mujoco_step66_return.zip'
RELEASE = ROOT / 'artifacts/DanceMotion-Step66-Motion-Qualification-Pilot.zip'
ORIGINAL = ROOT / 'work/step66_physics_project/data/mujoco_step50'
ORIGINAL_PACKAGE = ROOT / 'work/step66_recovered/DanceMotion-Step50-Whole-Body-Coordination'
PACKAGE = 'tools/mujoco_step66'
WORK = 'data/mujoco_step66'
AUDIT_PACKAGE = HERE / 'verified_release'
PRIOR_REPORT_SHA = '70eb372f6cd85dd814775eee3bdd7b6f92827b76006a122414aeb5c38c155bd9'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def strict(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, 'Duplicate JSON key: ' + key)
            result[key] = value
        return result
    def bad(value):
        raise ValueError('Nonfinite JSON literal: ' + value)
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=bad)


def finite_tree(value):
    if isinstance(value, float):
        require(math.isfinite(value), 'Nonfinite decoded numeric value')
    elif isinstance(value, dict):
        for item in value.values():
            finite_tree(item)
    elif isinstance(value, list):
        for item in value:
            finite_tree(item)


def archive_bytes(path):
    with ZipFile(path) as archive:
        names = set()
        raw = {}
        for item in archive.infolist():
            name = item.filename
            relative = PurePosixPath(name)
            kind = stat.S_IFMT(item.external_attr >> 16)
            require(name and not relative.is_absolute() and '\\' not in name
                    and '\0' not in name
                    and all(part not in ('', '.', '..') for part in name.split('/')),
                    'Unsafe ZIP member: ' + name)
            require(name not in names and not item.is_dir() and kind in (0, stat.S_IFREG)
                    and not (item.flag_bits & 1), 'Duplicate/nonordinary/encrypted ZIP member: ' + name)
            names.add(name)
            # ZipFile.read checks the stored CRC as it consumes every member.
            data = archive.read(item)
            require(len(data) == item.file_size, 'ZIP declared size mismatch: ' + name)
            raw[name] = data
        require(archive.testzip() is None, 'ZIP CRC check failed')
        return raw


def write_new_or_identical(path, raw):
    require(not path.is_symlink(), 'Unexpected local audit symlink')
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.is_file() and path.read_bytes() == raw, 'Existing audit extraction differs')
    else:
        with path.open('xb') as stream:
            stream.write(raw)


def json_rows(raw):
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
        for line in stream:
            require(line.strip(), 'Blank JSONL record')
            row = strict(line)
            finite_tree(row)
            yield row


def audit():
    supplied = archive_bytes(UPLOAD)
    released = archive_bytes(RELEASE)
    manifest = strict(supplied['return_manifest.json'])
    require(manifest['schema'] == 'dancemotion.step66.return_packet.v1', 'Unexpected return schema')
    require(manifest['execution_failed'] is False
            and manifest['publication_integrity_errors'] == [], 'Return packet declares a failure')
    require(set(supplied) == set(manifest['files']) | {'return_manifest.json'},
            'Return manifest member inventory differs')
    for name, entry in manifest['files'].items():
        raw = supplied[name]
        require(entry['bytes'] == len(raw) and entry['sha256'] == sha(raw),
                'Return manifest hash/size differs: ' + name)

    release_manifest = strict(released['SHA256SUMS.json'])
    require(set(released) == set(release_manifest) | {'SHA256SUMS.json'},
            'Released executable ZIP inventory differs from its manifest')
    for name, expected in release_manifest.items():
        require(sha(released[name]) == expected, 'Released ZIP payload differs: ' + name)
    returned_package = {name.removeprefix(PACKAGE + '/'): raw for name, raw in supplied.items()
                        if name.startswith(PACKAGE + '/')}
    require(set(returned_package) == set(released), 'Returned Step66 package inventory changed')
    for name, raw in released.items():
        require(returned_package[name] == raw, 'Returned code/evidence differs from released ZIP: ' + name)
        write_new_or_identical(AUDIT_PACKAGE / name, raw)
    print('STEP66_AUDIT_ARCHIVE_AND_RELEASE_EXACT', len(supplied), len(released), flush=True)

    prior_raw = (ORIGINAL / 'report.json').read_bytes()
    require(sha(prior_raw) == PRIOR_REPORT_SHA, 'Original accepted Step50 report hash differs')
    prior = strict(prior_raw)
    cp = strict(released['checkpoint.json'])
    migration = strict(released['migration.json'])
    receipt_path = 'data/step66_episode_installation.json'
    receipt = strict(supplied[receipt_path])
    require(receipt['schema'] == 'dancemotion.step66.shared_episode_installation.v1'
            and receipt['migration'] == migration, 'Returned source-migration receipt differs')
    require(receipt['historical_reports_rewritten'] is False, 'Migration declares a historical rewrite')
    require(cp['files']['data/mujoco_step50/report.json'] == PRIOR_REPORT_SHA
            == migration['parent_report_sha256'], 'Release parent binding differs')
    backup_directory = receipt['backup_directory']
    require(re.fullmatch(r'data/source_backups/step66-shared-episode-\d{8}T\d{12}Z', backup_directory),
            'Unexpected migration backup location')
    migration_rows = []
    for relative, entry in migration['files'].items():
        current = supplied[relative]
        payload = released[entry['payload']]
        require(current == payload and sha(current) == entry['after'], 'Installed migration payload changed')
        row = {'path': relative, 'after_sha256': sha(current), 'matches_released_payload': True}
        if entry['before'] is None:
            require(relative == 'src/support_aware_episode.py', 'Unexpected migration creation')
            row['before'] = 'absent_by_release_contract'
        else:
            backup = supplied[backup_directory + '/' + relative]
            original = (ORIGINAL_PACKAGE / PurePosixPath(relative).name).read_bytes()
            require(sha(backup) == entry['before'] == cp['files'][relative]
                    and backup == original, 'Original migration backup does not match accepted original bytes')
            require(prior['input_sha256'][relative] == entry['before'],
                    'Backup is not the corresponding accepted Step50 input')
            row.update(before_sha256=sha(backup), original_step50_bytes_equal=True)
        migration_rows.append(row)
    require(len(migration_rows) == 4, 'Migration scope changed')
    original_cp = strict((ORIGINAL_PACKAGE / 'checkpoint.json').read_bytes())
    updated_cp = strict(supplied['tools/mujoco_step50/checkpoint.json'])
    expected_cp = copy.deepcopy(original_cp)
    expected_cp['files']['src/support_aware_episode.py'] = migration['files']['src/support_aware_episode.py']['after']
    require(updated_cp == expected_cp, 'Current Step50 checkpoint changed beyond the shared dependency')
    original_manifest = strict((ORIGINAL_PACKAGE / 'SHA256SUMS.json').read_bytes())
    updated_manifest = strict(supplied['tools/mujoco_step50/SHA256SUMS.json'])
    expected_manifest = copy.deepcopy(original_manifest)
    for name in ('whole_study.py', 'checkpoint.json'):
        expected_manifest['files'][name] = migration['files']['tools/mujoco_step50/' + name]['after']
    require(updated_manifest == expected_manifest, 'Current Step50 manifest changed beyond the migration')

    # Only the already compared, exact released pure aggregation modules execute.
    sys.path.insert(0, str(AUDIT_PACKAGE))
    for name in ('dm66_common', 'dm66_reference', 'dm66_results'):
        require(name not in sys.modules, 'Preexisting project module would contaminate the audit')
    common = importlib.import_module('dm66_common')
    references = importlib.import_module('dm66_reference')
    results = importlib.import_module('dm66_results')
    for module in (common, references, results):
        require(Path(module.__file__).resolve().parent == AUDIT_PACKAGE,
                'Unexpected aggregation import location')
    report_raw = supplied[WORK + '/report.json']
    report = strict(report_raw)
    plan = strict(supplied[WORK + '/plan.json'])
    native_lineage = strict(supplied[WORK + '/lineage.json'])
    expected_plan = common.experiment_plan(prior)
    require(report['schema'] == common.SCHEMA
            and report['status'] == 'MOTION_QUALIFICATION_PILOT_EXECUTION_COMPLETE', 'Native completion schema/status differs')
    require(plan == report['plan'] == expected_plan, 'Frozen plan no longer equals the released plan')
    expected_sources = common.source_hashes(True)
    require(report['input_sha256'] == expected_sources and report['inputs_unchanged'] is True,
            'Reported current input closure differs from the released binding')
    expected_package = dict(release_manifest, **{'SHA256SUMS.json': sha(released['SHA256SUMS.json'])})
    require(report['package_sha256'] == expected_package, 'Native package hash map differs from release')
    require(report['parent_report_sha256'] == PRIOR_REPORT_SHA
            and report['model_sha256'] == prior['model_sha256'], 'Native ancestry/model binding differs')
    model_raw = supplied[WORK + '/actuated_model.xml']
    require(sha(model_raw) == report['model_sha256'] == cp['files']['data/mujoco_step50/actuated_model.xml']
            and model_raw == (ORIGINAL / 'actuated_model.xml').read_bytes(), 'Returned physical model changed')
    imported = report['actually_imported_scientific_sources']
    require(imported and all(expected_sources.get(name) == digest for name, digest in imported.items()),
            'Reported imported scientific sources are not the frozen closure')
    require(report['controller_channels'] == prior['controller_channels'], 'Controller channel routing changed')

    trials = report['trials']
    recomputed_qualification = results.qualification(trials, plan, prior)
    recomputed_lineage = results.lineage(trials, plan, prior)
    require(report['outcome'] == recomputed_qualification and native_lineage == recomputed_lineage,
            'Pure qualification/lineage reaggregation differs')
    require(recomputed_qualification['passed'] is True
            and report['motion_status'] == recomputed_qualification['status']
            == 'BOUNDED_ARM_COMPOSITION_PILOT_ESTABLISHED', 'Pilot does not have the stated bounded qualification')
    require(report['simulation_steps'] == sum(t['integration_steps'] for t in trials)
            == plan['maximum_integration_steps'] == 126000, 'Native integration budget/count differs')
    require(report['split_assignment'] == native_lineage['split_assignment'] == 'unassigned',
            'Dataset split was silently assigned')
    for key in ('automatic_promotion', 'approved_as_training_data', 'impact_model_qualified'):
        require(recomputed_qualification[key] is False, 'Qualification was promoted beyond declared scope')
    require(report['related_source_group'] == native_lineage['related_source_group'] == common.PARENT_GROUP,
            'Related source group changed')
    require(len(set(row['related_source_group'] for row in native_lineage['records'])) == 1,
            'Closely related source family was split')
    print('STEP66_AUDIT_MIGRATION_AND_AGGREGATES_EXACT', len(trials), 'trials', flush=True)

    prior_trials = {t['label']: t for t in prior['trials']}
    prior_review = strict((ORIGINAL / 'review_manifest.json').read_bytes())
    first_prior = next(json_rows((ORIGINAL / 'whole_left_1000hz_canonical.jsonl.gz').read_bytes()))
    expected_joints = set(first_prior['person']['local_rotations'])
    expected_person = set(first_prior['person'])
    dense_receipts = {}
    canonical_audits, regression_audits, review_audits, trial_summaries = [], [], [], []
    total_native_samples = total_canonical_samples = total_review_rows = 0
    for trial, item in zip(trials, plan['trial_plan']):
        label = trial['label']
        evaluation = strict(supplied[WORK + '/' + label + '_evaluation.json'])
        native_summary = strict(supplied[WORK + '/' + label + '_summary.json'])
        require(evaluation == trial, 'Final evaluation differs from report: ' + label)
        require(all(key in trial and trial[key] == value for key, value in native_summary.items()),
                'Recorded native summary differs from the finalized trial: ' + label)
        require(trial['completed'] is True and trial['powered'] is True and trial['stop_reason'] is None,
                'Incomplete/unpowered/stopped trial: ' + label)
        checks = trial['motion_verdict']['checks']
        require(len(checks) == 32 and all(value is True for value in checks.values())
                and trial['motion_verdict']['failed_checks'] == [], 'The complete measurement set did not pass')
        require(trial['pose_assignments_after_initialization'] == 0
                and trial['external_forces_or_root_actuators'] is False, 'Trial declares injected/repaired state')
        require(trial['fall_events']['states_observed'] == trial['trace_samples']
                and trial['fall_events']['fall_detected'] is False, 'Fall observation coverage or event differs')
        quality = trial['observation_quality']
        require(quality['observation_completed'] is True
                and quality['recording_is_a_successful_declared_motion'] is True
                and quality['within_prior_proxy_budgets'] is True
                and all(value is True for value in quality['proxy_quality_checks'].values())
                and quality['approved_as_training_data'] is False
                and quality['human_fall_realism_validated'] is False, 'Observation quality claims differ')
        total_native_samples += trial['trace_samples']
        path = WORK + '/' + trial['canonical_file']
        raw = supplied[path]
        require(sha(raw) == trial['canonical_sha256'], 'Canonical receipt hash differs')
        canonical_manifest = manifest['files'][path]
        require(canonical_manifest['representation'] == 'complete_100Hz_canonical_recording'
                and canonical_manifest['samples'] == trial['canonical_samples'], 'Canonical representation differs')
        timestamps = []
        ids = set()
        quaternion_max_error = 0.
        last_person = None
        for i, row in enumerate(json_rows(raw)):
            require(set(row) == {'time_seconds', 'person'}, 'Canonical row schema differs')
            t, person = row['time_seconds'], row['person']
            require(abs(t - i * .01) < 1e-8 and (not timestamps or t > timestamps[-1]),
                    'Canonical 100Hz clock is incomplete/nonmonotonic')
            require(set(person) == expected_person and set(person['local_rotations']) == expected_joints,
                    'Canonical person/joint inventory differs from the accepted body')
            require(isinstance(person['root_position'], list) and len(person['root_position']) == 3
                    and all(type(v) in (int, float) for v in person['root_position']), 'Invalid canonical root')
            for name, quaternion in person['local_rotations'].items():
                require(isinstance(quaternion, list) and len(quaternion) == 4
                        and all(type(v) in (int, float) for v in quaternion), 'Invalid canonical quaternion: ' + name)
                norm_error = abs(math.hypot(*quaternion) - 1.)
                require(norm_error < 1e-8, 'Canonical quaternion is not unit length')
                quaternion_max_error = max(quaternion_max_error, norm_error)
            ids.add(person['id'])
            timestamps.append(t)
            last_person = person
        require(len(timestamps) == trial['canonical_samples'] == 1401
                and timestamps[0] == 0. and abs(timestamps[-1] - trial['duration_s']) < 1e-8,
                'Complete canonical clock/count differs')
        require(ids == {'physics_dancer_001'} and last_person == trial['final_canonical_state'],
                'Canonical identity/final state differs')
        total_canonical_samples += len(timestamps)
        canonical_audits.append({'label': label, 'path': path, 'sha256': sha(raw),
                                'samples': len(timestamps), 'joint_count': len(expected_joints),
                                'first_time_s': timestamps[0], 'last_time_s': timestamps[-1],
                                'maximum_quaternion_norm_error': quaternion_max_error,
                                'final_state_equals_native_receipt': True})
        dense_name = WORK + '/' + trial['trace_file']
        require(dense_name not in supplied, 'Unexpected dense native stream in subset return packet')
        expected_dense = {'sha256': trial['trace_sha256'], 'samples': trial['trace_samples'],
                          'representation': 'complete_dense_native_recording_retained_locally'}
        dense_receipts[dense_name] = expected_dense
        if item['baseline_label']:
            old = prior_trials[item['baseline_label']]
            original = (ORIGINAL / old['canonical_file']).read_bytes()
            require(sha(original) == old['canonical_sha256'] and raw == original,
                    'Full returned regression canonical bytes differ from original Step50')
            require(trial['trace_sha256'] == old['trace_sha256'],
                    'Regression dense-recording receipt hash does not equal original Step50')
            require(trial['reference'] == old['reference']
                    and trial['motion_verdict'] == old['motion_verdict'], 'Regression descriptor/verdict changed')
            prefix = trial['prefix_reproduction']
            require(prefix['passed'] is True and prefix['all_compared_values_exactly_equal'] is True
                    and prefix['states_checked'] == prefix['required_states'] == old['trace_samples']
                    and all(value == 0. for value in prefix['maximum_absolute_differences'].values()),
                    'Dense native-prefix receipt does not report exact full comparison')
            regression_audits.append({
                'label': label, 'original_label': old['label'],
                'canonical_bytes_independently_equal': True, 'canonical_sha256': sha(raw),
                'dense_sha256_receipt_equals_original': True, 'dense_sha256': trial['trace_sha256'],
                'native_reported_exact_prefix_states': prefix['states_checked'],
                'reported_maximum_differences': prefix['maximum_absolute_differences'],
                'dense_stream_not_in_return_independent_dense_comparison_not_repeated': True,
            })
        for key in ('diagnostic_trace', 'controller_trace'):
            entry = trial[key]
            original_name = WORK + '/' + entry['file']
            review_name = original_name.removesuffix('.jsonl.gz') + '_review_100hz.jsonl.gz'
            review = manifest['files'][review_name]
            stride = round(.01 / trial['timestep_s'])
            require(review['representation'] == 'sampled_native_rows'
                    and review['source_file'] == original_name
                    and review['source_sha256'] == entry['sha256']
                    and review['source_samples'] == entry['states'] == trial['trace_samples']
                    and review['selected_samples'] == 1401
                    and review['native_stride'] == stride
                    and review['original_timestamps_and_indices_retained'] is True,
                    'Sampled telemetry provenance/count differs')
            require(original_name not in supplied, 'Dense telemetry unexpectedly substituted into return')
            dense_receipts[original_name] = {
                'sha256': entry['sha256'], 'samples': entry['states'],
                'representation': 'complete_dense_native_telemetry_retained_locally'}
            count = 0
            for index, row in enumerate(json_rows(supplied[review_name])):
                require(type(row['integration_index']) is int and row['integration_index'] == index * stride,
                        'Review telemetry integration indices differ')
                require(row['time_seconds'] == timestamps[index], 'Review and canonical native clocks differ')
                if 'nominal_time_seconds' in row:
                    require(abs(row['nominal_time_seconds'] - index * .01) < 1e-10,
                            'Review nominal clock differs')
                if key == 'controller_trace':
                    require(row['no_external_force_injection'] is True, 'Review row declares external force injection')
                count += 1
            require(count == review['selected_samples'], 'Review telemetry row count differs')
            total_review_rows += count
            record = {'label': label, 'kind': key, 'file': review_name,
                      'rows': count, 'native_stride': stride,
                      'timestamps_equal_complete_canonical': True,
                      'source_sha256': entry['sha256']}
            if item['baseline_label']:
                old = prior_trials[item['baseline_label']]
                old_name = old[key]['file'].removesuffix('.jsonl.gz') + '_review_100hz.jsonl.gz'
                old_raw = (ORIGINAL / old_name).read_bytes()
                old_meta = prior_review['files'][old_name]
                require(sha(old_raw) == old_meta['sha256']
                        and old_meta['source_sha256'] == old[key]['sha256'], 'Original review subset provenance differs')
                require(supplied[review_name] == old_raw, 'Regression returned review bytes differ from original review')
                record['original_step50_review_bytes_independently_equal'] = True
            review_audits.append(record)
        trial_summaries.append({'label': label, 'reference': item['reference'], 'group': trial['group'],
                                'timestep_s': trial['timestep_s'], 'integration_steps': trial['integration_steps'],
                                'trace_samples': trial['trace_samples'], 'canonical_samples': trial['canonical_samples'],
                                'passed_measurement_requirements': len(checks), 'fall_detected': False,
                                'source_lineage_split': 'unassigned'})
    require(manifest['local_native_streams'] == dense_receipts, 'Local dense-stream receipt inventory differs')
    require(total_native_samples == 126006 and total_canonical_samples == 8406 and total_review_rows == 16812,
            'Combined sample inventory differs')
    print('STEP66_AUDIT_CANONICAL_AND_REVIEW_CLOCKS_VERIFIED', total_canonical_samples, total_review_rows, flush=True)

    handoff = strict(supplied[WORK + '/handoff.json'])
    process = strict(supplied[WORK + '/native_process.json'])
    preflight = strict(supplied[WORK + '/preflight.json'])
    require(handoff['status'] == 'STEP66_AGGREGATE_REVIEW_COMPLETE'
            and handoff['native_report_sha256'] == sha(report_raw)
            and handoff['physical_outcome'] == report['motion_status'], 'Handoff report binding differs')
    command = process['command']
    require(handoff['execution']['command'] == command
            and handoff['execution']['returncode'] == process['returncode'] == 0
            and process['child_exit_observed'] is True, 'Native execution receipt differs')
    project = command[-1]
    require(command == [project + '/tools/mujoco_step34/.venv/bin/python', '-u', '-B',
                        project + '/tools/mujoco_step66/dm66_study.py', '--project', project],
            'Native child command differs from the released runner')
    require(report['elapsed_seconds'] > 0.
            and handoff['elapsed_seconds'] >= process['elapsed_seconds'] >= report['elapsed_seconds'],
            'Native/runner elapsed times are inconsistent')
    require(report['runtime']['mujoco'] == report['mujoco_version'] == '3.14.0'
            and preflight['runtime'] == {key: report['runtime'][key] for key in ('python', 'mujoco', 'numpy')},
            'Native runtime version receipts differ')
    approval = strict(released['evidence/step65_visual_approval.json'])
    require(report['step65_visual_approval'] == preflight['step65_visual_approval'] == approval,
            'Step65 approval evidence was changed')
    require(preflight['dense_original_baselines_required'] is True
            and preflight['simulation_steps_at_this_point'] == 0, 'Preflight scope differs')
    native_log = supplied[WORK + '/native_execution.log'].decode('utf-8')
    run_labels = re.findall(r'^STEP66_RUN (\S+) ', native_log, flags=re.M)
    recorded_labels = re.findall(r'^STEP66_RECORDED (\S+) ', native_log, flags=re.M)
    require(run_labels == recorded_labels == [t['label'] for t in trials], 'Execution log trial order differs')
    require(native_log.count('STEP66_ACCEPTED_WHOLE_LEFT_REPRODUCED ') == 2
            and 'STEP66_NATIVE_STOP' not in native_log and 'Traceback (most recent call last)' not in native_log,
            'Native log contains a failed/missing regression or stop')
    require(not any('/runner_failure.json' in name or '/native_failure.json' in name for name in supplied),
            'A failure sidecar is present in the success archive')
    native_probes = {}
    for filename, expected_status, count_key in (
        ('actuation_report.json', 'MUJOCO_ACTUATION_VERIFIED', None),
        ('captured_optimizer_regression.json', 'CAPTURED_QP_REPAIR_VERIFIED', 'physics_steps'),
        ('controller_native_probe.json', 'BALANCE_POLICY_NATIVE_CONTROLS_VERIFIED', 'simulation_steps'),
        ('relative_orientation_probe.json', 'TORSO_RELATIVE_ORIENTATION_NATIVE_VERIFIED', 'simulation_steps'),
    ):
        value = strict(supplied[WORK + '/' + filename])
        require(value['status'] == expected_status, 'Unexpected native probe receipt: ' + filename)
        if count_key:
            require(value[count_key] == 0, 'Native probe claims integrated episodes')
        native_probes[filename] = {'status': value['status'], 'sha256': sha(supplied[WORK + '/' + filename]),
                                   'scope': 'Returned native probe receipt inspected; probe not rerun by this audit.'}
    geometry = strict(supplied[WORK + '/target_geometry.json'])
    old_geometry = strict((ORIGINAL / 'target_geometry.json').read_bytes())
    require(geometry['regression_left'] == old_geometry['whole_left'], 'Regression target geometry differs')
    require(all(value == old_geometry['relative_measurements']['whole_left']
                for value in geometry['relative_measurements'].values()), 'Relative target descriptor changed')
    require('mujoco' not in sys.modules, 'Audit unexpectedly imported the native engine')

    inventory = [{'path': name, 'bytes': len(raw), 'sha256': sha(raw),
                  'representation': manifest['files'].get(name, {}).get('representation', 'return_manifest')}
                 for name, raw in sorted(supplied.items())]
    return {
        'schema': 'dancemotion.step66.independent_return_handoff_audit.v1',
        'status': 'STEP66_RETURN_HANDOFF_AUDIT_PASSED',
        'blockers': [],
        'input_upload': {'path': str(UPLOAD.relative_to(ROOT)), 'sha256': sha(UPLOAD.read_bytes()),
                         'bytes': UPLOAD.stat().st_size},
        'released_executable_zip': {'path': str(RELEASE.relative_to(ROOT)), 'sha256': sha(RELEASE.read_bytes()),
                                    'bytes': RELEASE.stat().st_size},
        'native_report_sha256': sha(report_raw),
        'parent_step50_report_sha256': PRIOR_REPORT_SHA,
        'archive': {'members': len(supplied), 'manifest_hash_and_size_entries_verified': len(manifest['files']),
                    'all_member_crcs_checked': True, 'ordinary_duplicate_free_paths': True,
                    'publication_integrity_errors': [], 'complete_return_inventory': inventory},
        'release_match': {'returned_package_members': len(returned_package),
                          'every_returned_package_byte_equals_released_zip': True,
                          'native_package_hash_map_equals_release': True},
        'migration': {'receipt_path': receipt_path, 'backup_directory': backup_directory,
                      'entries': migration_rows, 'actual_original_backups_verified': 3,
                      'current_step50_checkpoint_and_manifest_only_declared_changes': True},
        'native_binding_receipts': {'frozen_current_input_paths': len(expected_sources),
                                   'reported_imported_scientific_sources': len(imported),
                                   'reported_input_and_import_hashes_match_released_contract': True,
                                   'model_identical_to_original_step50_bytes': True,
                                   'runtime': report['runtime'], 'native_elapsed_seconds': report['elapsed_seconds'],
                                   'local_files_not_in_packet_were_not_reopened_by_this_audit': True},
        'native_outcome': {'status': report['motion_status'], 'all_six_trials_completed_and_passed': True,
                           'integration_steps': report['simulation_steps'], 'dense_state_samples_reported': total_native_samples,
                           'canonical_samples_independently_checked': total_canonical_samples,
                           'complete_measurement_requirements_per_trial': 32,
                           'pure_plan_qualification_and_lineage_reaggregation_equal': True,
                           'trials': trial_summaries},
        'canonical_streams': canonical_audits,
        'regression_comparisons': regression_audits,
        'review_telemetry': {'rows_independently_parsed': total_review_rows, 'files': review_audits,
                             'scope': '100Hz native-row subsets checked for hashes, declared provenance, indices, finite numbers and exact clocks. These checks do not remeasure omitted dense extrema or physical success.'},
        'local_dense_streams': {'receipts': len(dense_receipts), 'inventory_and_hashes_match_finalized_trials': True,
                                'dense_files_provided_in_return': False, 'independent_dense_native_rescoring_performed': False},
        'execution_handoff': {'native_command': command, 'native_exit_observed': True, 'returncode': 0,
                              'native_log_trial_order_matches_plan': True, 'preflight_and_final_runtime_receipts_equal': True,
                              'handoff_report_digest_equal': True, 'native_probes': native_probes},
        'lineage': {'related_source_group': native_lineage['related_source_group'],
                    'split_assignment': 'unassigned', 'approved_as_training_data': False,
                    'automatic_promotion': False, 'impact_model_qualified': False},
        'audit_scope': {'native_engine_imported': False, 'native_simulation_steps': 0,
                        'rendering_performed': False, 'source_or_user_upload_modified': False,
                        'new_rendered_images_present_in_return': False,
                        'qualification_interpretation': 'Consistent returned native evidence for the released, bounded fixed-stance arm-composition pilot. Dense physical scores are the native run receipts, not an independent rescore from review subsets.'},
    }


def main():
    initial = {str(path): sha(path.read_bytes()) for path in (UPLOAD, RELEASE, ORIGINAL / 'report.json')}
    try:
        record = audit()
        require(initial == {str(path): sha(Path(path).read_bytes()) for path in initial}, 'An original input changed during audit')
        record['original_inputs_unchanged_during_audit'] = True
        record['audit_program_sha256'] = sha(Path(__file__).read_bytes())
        destination = HERE / 'audit.json'
        with destination.open('x') as stream:
            json.dump(record, stream, indent=2, allow_nan=False)
            stream.write('\n')
        print(record['status'], str(destination), flush=True)
        print('QUALIFIED', record['native_outcome']['status'], 'CANONICAL_SAMPLES',
              record['native_outcome']['canonical_samples_independently_checked'], flush=True)
        return 0
    except Exception as error:
        failure = {'status': 'STEP66_RETURN_AUDIT_STOPPED', 'error_type': type(error).__name__,
                   'error': str(error), 'traceback': traceback.format_exc(),
                   'input_sha256': initial, 'native_steps': 0}
        destination = HERE / 'audit_failure.json'
        with destination.open('x') as stream:
            json.dump(failure, stream, indent=2, allow_nan=False)
            stream.write('\n')
        print(failure['traceback'], file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
