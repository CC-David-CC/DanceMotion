"""Aggregate existing motion verdicts and package honest native evidence."""
from __future__ import annotations

import gzip
import math
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from dm66_common import (HERE, WORK, PACKAGE, PARENT_GROUP, INSTALL_RECEIPT,
                         require, digest, strict, encoded, safe, publish, read, experiment_plan)
import dm66_reference as references


def qualification(trials, plan, prior):
    """A pilot outcome composes complete native verdicts; it invents no score."""
    schedule = references.plan_trials()
    require(plan == experiment_plan(prior),
            'Frozen pilot plan differs')
    require([t['label'] for t in trials] == [p['label'] for p in schedule],
            'Native trial order/coverage is incomplete or duplicated')
    accepted = {t['label']: t for t in prior['trials']}
    expected_checks = set(accepted['whole_left_1000hz']['motion_verdict']['checks'])
    passes = {}
    for trial, item in zip(trials, schedule):
        label = item['label']
        require(type(trial['completed']) is bool and trial['timestep_s'] == item['timestep_s'],
                'Invalid trial completion or integration clock: ' + label)
        require(trial['reference']['timeline'] == plan['references'][item['reference']],
                'Native trial reference differs: ' + label)
        require(trial['group'] == item['group'], 'Trial role differs from plan')
        verdict = trial['motion_verdict']
        checks = verdict['checks']
        require(set(checks) == expected_checks and all(type(v) is bool for v in checks.values()),
                'Existing complete measurement requirements were changed: ' + label)
        require(type(verdict['passed']) is bool and verdict['passed'] == all(checks.values())
                and verdict['failed_checks'] == [k for k, value in checks.items() if not value],
                'Motion verdict is internally inconsistent: ' + label)
        steps = trial['integration_steps']
        require(type(steps) is int and 0 <= steps <= round(item['duration_s'] / item['timestep_s'])
                and trial['trace_samples'] == steps + 1, 'Native integration coverage differs')
        require(math.isfinite(trial['duration_s']) and trial['duration_s'] >= 0,
                'Native duration is invalid')
        if trial['completed']:
            require(steps == round(item['duration_s'] / item['timestep_s'])
                    and abs(trial['duration_s'] - item['duration_s']) < 1e-8,
                    'Completed trial did not reach its declared horizon')
        if item['baseline_label']:
            old = accepted[item['baseline_label']]
            require(trial['reference'] == old['reference']
                    and trial['prefix_reproduction']['passed'] is True
                    and trial['canonical_sha256'] == old['canonical_sha256']
                    and verdict == old['motion_verdict'], 'Accepted regression did not reproduce')
        passes[label] = trial['completed'] and verdict['passed']
    conditions = {
        key: {
            'trials': [p['label'] for p in schedule if p['reference'] == key],
            'passed_at_both_rates': all(passes[p['label']] for p in schedule if p['reference'] == key),
        }
        for key in references.KEYS
    }
    passed = all(value['passed_at_both_rates'] for value in conditions.values())
    return {
        'status': 'BOUNDED_ARM_COMPOSITION_PILOT_ESTABLISHED' if passed else 'ARM_COMPOSITION_PILOT_NOT_ESTABLISHED',
        'passed': passed,
        'conditions': conditions,
        'trial_passes': passes,
        'failed_trials': [name for name, value in passes.items() if not value],
        'execution_completed': True,
        'physical_qualification_scope': 'These two declared arm compositions with the accepted fixed-stance bend and torso motion, at both declared rates.',
        'automatic_promotion': False,
        'approved_as_training_data': False,
        'impact_model_qualified': False,
        'split_assignment': 'unassigned',
    }


def lineage(trials, plan, prior):
    qualification(trials, plan, prior)
    rows = []
    for trial, item in zip(trials, plan['trial_plan']):
        rows.append({
            'label': trial['label'],
            'source_kind': 'fresh_native_simulation',
            'role': item['group'],
            'reference_group': item['reference'],
            'related_source_group': PARENT_GROUP,
            'split_assignment': 'unassigned',
            'parent_report_sha256': plan['parent_report_sha256'],
            'reference_sha256': references.value_digest(trial['reference']),
            'timestep_s': trial['timestep_s'],
            'dense_recording_sha256': trial['trace_sha256'],
            'canonical_recording_sha256': trial['canonical_sha256'],
            'native_recording_complete': trial['completed'],
            'motion_qualified': trial['completed'] and trial['motion_verdict']['passed'],
            'approved_as_training_data': False,
        })
    return {
        'schema': 'dancemotion.step66.motion_source_lineage.v1',
        'related_source_group': PARENT_GROUP,
        'split_assignment': 'unassigned',
        'records': rows,
        'existing_catalog_modified': False,
        'rule': 'Keep accepted parent motions, these closely related compositions, paired rate witnesses, and their downstream cameras/instances in one related source group. Do not split them by frame, camera, person copy, rate, or this new report filename.',
    }


def check_trial_artifacts(out, trial):
    """Publication checks bytes/coverage, without recomputing physical scores."""
    for file_key, hash_key in (('trace_file', 'trace_sha256'), ('canonical_file', 'canonical_sha256')):
        path = safe(out, trial[file_key])
        require(digest(path.read_bytes()) == trial[hash_key], 'Native output changed: ' + path.name)
    canonical = gzip.decompress(safe(out, trial['canonical_file']).read_bytes()).splitlines()
    require(len(canonical) == trial['canonical_samples'], 'Canonical row coverage differs')
    for key in ('diagnostic_trace', 'controller_trace'):
        entry = trial[key]
        require(digest(safe(out, entry['file']).read_bytes()) == entry['sha256'],
                'Native telemetry changed: ' + entry['file'])
        require(entry['states'] == trial['trace_samples'], 'Native telemetry count differs')


def sampled_telemetry(out, trial, key):
    entry = trial[key]
    raw = safe(out, entry['file']).read_bytes()
    require(digest(raw) == entry['sha256'], 'Telemetry changed during publication')
    stride = round(.01 / trial['timestep_s'])
    require(stride > 0 and abs(stride * trial['timestep_s'] - .01) < 1e-12,
            'Review clock is not an exact native subset')
    selected, count = [], 0
    for line in gzip.decompress(raw).splitlines():
        row = strict(line)
        require(row['integration_index'] == count, 'Telemetry native row order differs')
        if count % stride == 0 or count == trial['integration_steps']:
            selected.append(line)
        count += 1
    require(count == entry['states'] == trial['trace_samples'], 'Telemetry coverage differs')
    name = entry['file'].removesuffix('.jsonl.gz') + '_review_100hz.jsonl.gz'
    raw = gzip.compress(b'\n'.join(selected) + b'\n', mtime=0)
    return name, raw, {
        'representation': 'sampled_native_rows',
        'source_file': WORK + '/' + entry['file'],
        'source_sha256': entry['sha256'],
        'source_samples': count,
        'selected_samples': len(selected),
        'native_stride': stride,
        'original_timestamps_and_indices_retained': True,
    }


def return_packet(root, destination, trials, failure=False):
    """Keep full canonical files; retain dense sources locally with exact hashes.

    Failed attempts include unfinalized stream bytes, even if an interrupted gzip
    is unreadable. Such bytes remain explicitly partial and receive no verdict.
    """
    out = safe(root, WORK)
    manifest = {
        'schema': 'dancemotion.step66.return_packet.v1',
        'execution_failed': failure,
        'dense_scoring_scope': 'All original dense integration, observer and controller streams remain in the local data/mujoco_step66 directory. Review telemetry is a native-row subset, not every state or extrema.',
        'files': {},
        'local_native_streams': {},
        'publication_integrity_errors': [],
    }
    handled = set()
    def add(archive, name, raw, details=None):
        require(name not in manifest['files'], 'Duplicate return member: ' + name)
        archive.writestr(name, raw)
        manifest['files'][name] = {'sha256': digest(raw), 'bytes': len(raw),
                                   **(details or {'representation': 'complete_file'})}
    with ZipFile(destination, 'x', compression=ZIP_DEFLATED) as archive:
        for trial in trials:
            # Failed publication preserves observed bytes even when a finalized
            # receipt no longer matches them. It never relabels them as verified.
            try:
                check_trial_artifacts(out, trial)
                sampled = [sampled_telemetry(out, trial, key)
                           for key in ('diagnostic_trace', 'controller_trace')]
            except Exception as error:
                if not failure:
                    raise
                manifest['publication_integrity_errors'].append({
                    'trial': trial.get('label'), 'error_type': type(error).__name__, 'error': str(error),
                    'handling': 'Available original bytes included as unverified streams; receipt is preserved separately.'})
                continue
            name = trial['canonical_file']
            add(archive, WORK + '/' + name, safe(out, name).read_bytes(),
                {'representation': 'complete_100Hz_canonical_recording', 'samples': trial['canonical_samples']})
            handled.add(name)
            dense = trial['trace_file']
            handled.add(dense)
            manifest['local_native_streams'][WORK + '/' + dense] = {
                'sha256': trial['trace_sha256'], 'samples': trial['trace_samples'], 'representation': 'complete_dense_native_recording_retained_locally'}
            for key, (name, raw, details) in zip(('diagnostic_trace', 'controller_trace'), sampled):
                add(archive, WORK + '/' + name, raw, details)
                original = trial[key]['file']
                handled.add(original)
                manifest['local_native_streams'][WORK + '/' + original] = {
                    'sha256': trial[key]['sha256'], 'samples': trial[key]['states'], 'representation': 'complete_dense_native_telemetry_retained_locally'}
        for path in sorted(out.iterdir()):
            require(not path.is_symlink() and path.is_file(), 'Unexpected output directory entry')
            if path.name in handled:
                continue
            details = {'representation': 'unverified_or_unfinalized_native_stream_bytes', 'verified_physical_verdict': False} if path.name.endswith('.jsonl.gz') else None
            require(failure or details is None, 'Unclaimed native stream in completed experiment')
            add(archive, WORK + '/' + path.name, path.read_bytes(), details)
        for path in sorted(HERE.rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts:
                add(archive, PACKAGE + '/' + path.relative_to(HERE).as_posix(), path.read_bytes())
        receipt = read(root, INSTALL_RECEIPT)
        add(archive, INSTALL_RECEIPT, safe(root, INSTALL_RECEIPT).read_bytes())
        for relative, entry in receipt['migration']['files'].items():
            add(archive, relative, safe(root, relative).read_bytes())
            if entry['before'] is not None:
                backup = receipt['backup_directory'] + '/' + relative
                add(archive, backup, safe(root, backup).read_bytes())
        archive.writestr('return_manifest.json', encoded(manifest))
    return manifest


def verify_return_packet(destination):
    with ZipFile(destination) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)), 'Duplicate return archive member')
        manifest = strict(archive.read('return_manifest.json'))
        require(set(names) == set(manifest['files']) | {'return_manifest.json'},
                'Return archive inventory differs')
        for name, record in manifest['files'].items():
            raw = archive.read(name)
            require(len(raw) == record['bytes'] and digest(raw) == record['sha256'],
                    'Return archive bytes differ: ' + name)
    return manifest
