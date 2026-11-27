#!/usr/bin/env python3
"""Audit Step68's returned handoff bytes without running any native engine.

The original .blend files are deliberately not substituted. Their bindings are
checked against prior native inspection receipts; their bytes remain absent.
Geometry/ray recomputation is a separate audit.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import stat
import zipfile


ROOT = Path(__file__).resolve().parents[2]
EXPECTED_RETURN_SHA = 'ed925baeeeaaf01669b9cee5a7f5d39932567d20377e98edf94bd0cc76e50735'
EXPECTED_ISSUED_SHA = 'f2d1b434364ac137af1ee4a6bb0be5a4076d096be6f5743f66125c81d69e79e8'
PREFIX = 'tools/exposure_step68/'
WORK = 'data/exposure_step68/'
NAMES = ('synchronous', 'cross_phase')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def sha(path):
    return digest(Path(path).read_bytes())


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()


def strict_json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, 'Duplicate JSON key: ' + key)
            result[key] = value
        return result

    def bad(value):
        raise ValueError('Nonfinite JSON constant: ' + value)

    result = json.loads(raw, object_pairs_hook=pairs, parse_constant=bad)

    def walk(value):
        if isinstance(value, float):
            require(math.isfinite(value), 'Nonfinite JSON number')
        elif isinstance(value, dict):
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    walk(result)
    return result


def relative(value):
    require(isinstance(value, str) and value, 'Empty/nonstring path')
    require('\\' not in value and '\0' not in value, 'Nonordinary path: ' + value)
    path = PurePosixPath(value)
    require(not path.is_absolute() and str(path) == value, 'Nonrelative path: ' + value)
    require(all(part not in ('', '.', '..') for part in value.split('/')), 'Unsafe path: ' + value)
    return value


def ordinary(root, name):
    path = root
    for part in relative(name).split('/'):
        path /= part
        require(not path.is_symlink(), 'Symlink: ' + str(path))
    require(path.is_file(), 'Missing file: ' + str(path))
    return path


def read(root, name):
    return strict_json(ordinary(root, name).read_bytes())


def inventory(archive):
    with zipfile.ZipFile(archive) as handle:
        entries = handle.infolist()
        names = [entry.filename for entry in entries]
        require(len(names) == len(set(names)), 'Duplicate ZIP member')
        require(handle.testzip() is None, 'ZIP CRC failure')
        for entry in entries:
            relative(entry.filename)
            kind = stat.S_IFMT(entry.external_attr >> 16)
            require(not entry.is_dir() and kind in (0, stat.S_IFREG), 'Nonordinary ZIP member')
        payload = {name: handle.read(name) for name in names}
    return payload, {'bytes': archive.stat().st_size, 'sha256': sha(archive),
                     'members': len(entries), 'expanded_bytes': sum(x.file_size for x in entries)}


def main(args):
    returned = args.returned.resolve()
    prior = args.prior.resolve()
    payload, zip_stats = inventory(args.archive)
    require(zip_stats['sha256'] == EXPECTED_RETURN_SHA, 'Returned archive differs from supplied upload')
    manifest = strict_json(payload['return_manifest.json'])
    require(manifest['schema'] == 'dancemotion.step68.return.v1', 'Wrong return schema')
    require(set(payload) == set(manifest['files']) | {'return_manifest.json'}, 'Manifest inventory mismatch')
    for name, expected in manifest['files'].items():
        require(digest(payload[name]) == expected, 'Returned payload hash mismatch: ' + name)
        require(ordinary(returned, name).read_bytes() == payload[name], 'Extracted copy differs: ' + name)
    require(ordinary(returned, 'return_manifest.json').read_bytes() == payload['return_manifest.json'],
            'Extracted manifest differs')
    require({p.relative_to(returned).as_posix() for p in returned.rglob('*') if p.is_file()} == set(payload),
            'Unexpected extracted file')

    json_files = gzip_json_files = 0
    for name, raw in payload.items():
        if name.endswith('.json'):
            strict_json(raw)
            json_files += 1
        elif name.endswith('.json.gz'):
            strict_json(gzip.decompress(raw))
            gzip_json_files += 1

    issued, issued_stats = inventory(args.issued)
    require(issued_stats['sha256'] == EXPECTED_ISSUED_SHA, 'Issued package hash differs')
    package_hashes = strict_json(issued['SHA256SUMS.json'])
    require(set(issued) == set(package_hashes) | {'SHA256SUMS.json'}, 'Issued manifest inventory differs')
    require({name.removeprefix(PREFIX) for name in payload if name.startswith(PREFIX)} == set(issued),
            'Returned package inventory differs from release')
    for name, raw in issued.items():
        require(payload[PREFIX + name] == raw, 'Returned package differs from release: ' + name)
        if name in package_hashes:
            require(digest(raw) == package_hashes[name], 'Issued package payload hash mismatch: ' + name)

    report = read(returned, WORK + 'report.json')
    plan = read(returned, WORK + 'plan.json')
    checkpoint = strict_json(issued['checkpoint.json'])
    design = strict_json(issued['design.json'])
    preflight = strict_json(issued['evidence/source_preflight.json'])
    require(report['schema'] == 'dancemotion.step68.surface_exposure_verification.v1', 'Wrong report schema')
    require(report['status'] == 'NEW_MOTION_SURFACE_EXPOSURE_VERIFIED', 'Wrong report status')
    require(plan['schema'] == 'dancemotion.step68.surface_exposure_plan.v1', 'Wrong plan schema')
    require(report['package_sha256'] == package_hashes, 'Report package receipt differs')
    require(report['checkpoint_sha256'] == plan['checkpoint_sha256'] == checkpoint['files'],
            'Ordinary checkpoint receipt differs')
    require(report['native_files_sha256'] == plan['native_files'] == checkpoint['native_files'],
            'Native file receipt differs')
    require(manifest['prior_files_referenced_not_duplicated'] == {**checkpoint['files'], **checkpoint['native_files']},
            'Prior input manifest differs')
    require(report['output_sha256'] == {k: v for k, v in manifest['files'].items() if k != WORK + 'report.json'},
            'Report output hashes differ')
    require(plan['design_sha256'] == digest(issued['design.json']), 'Design hash differs')
    require(plan['cases'] == design['cases'], 'Frozen case specifications differ from issued design')
    require(sha(returned / WORK / 'plan.json') == preflight['plan_sha256'], 'Plan differs from source preflight')
    require(sha(args.step67_archive) == checkpoint['step67_return_zip_sha256'], 'Previous Step67 upload differs')
    require(sha(ordinary(prior, 'data/motion_step67/report.json')) == checkpoint['step67_report_sha256'],
            'Step67 report differs')
    for name, expected in checkpoint['files'].items():
        require(sha(ordinary(prior, name)) == expected, 'Prior checkpoint file mismatch: ' + name)
    require(report['scientific_source_sha256'] == preflight['scientific_source_sha256'],
            'Imported scientific source receipt differs from issued preflight')
    for name, expected in report['scientific_source_sha256'].items():
        require(checkpoint['files'].get(name) == expected, 'Unknown scientific source: ' + name)
        require(sha(ordinary(prior, name)) == expected, 'Scientific source differs: ' + name)
    require(not set(payload).intersection(checkpoint['files']), 'Prior ordinary inputs unexpectedly copied into return')
    require(not set(payload).intersection(checkpoint['native_files']), 'Original native files unexpectedly included')
    for name in checkpoint['native_files']:
        require(not (prior / name).exists() and not (returned / name).exists(),
                'Native file availability changed: update scope before claiming this audit')
    require(payload[WORK + 'step67_review.json'] == issued['evidence/step67_review.json'],
            'Visual review record was changed')

    for key in ('animation_rebuilt', 'native_scene_saved', 'learned_inference', 'training_approved'):
        require(report[key] is False, 'Unexpected operation/approval: ' + key)
    for key in ('new_images', 'simulation_steps'):
        require(report[key] == 0, 'Unexpected work claimed: ' + key)
    require(report['source_episodes'] == 2 and report['related_source_groups'] == 1, 'Source grouping differs')
    require(report['split_assignment'] == plan['split_assignment'] == 'unassigned', 'Split was promoted')
    require(report['step67_user_visual_review'] == report['exposure_review'] == 'pending_user_observations',
            'Visual approval was inferred')
    require(report['runtime_sources_replaced'] == [] and report['all_bound_inputs_unchanged'] is True,
            'Source replacement/mutation reported')
    require([case['name'] for case in plan['cases']] == list(NAMES), 'Case order differs')
    require([case['name'] for case in report['cases']] == list(NAMES), 'Report case order differs')
    require(len(report['commands']) == 2, 'Unexpected child command count')

    audit_cases = []
    all_worlds, all_obs, all_episodes = set(), set(), set()
    common_lineage = None
    referenced_inputs_checked = receipt_only_inputs = asset_checks = 0
    domains_full = controls_checked = 0
    png_paths = set()
    expected_counts = {'images_reused': 60, 'world_timestamps': 12, 'timestamped_joint_targets': 384,
                       'joint_queries': 1920, 'surface_queries': 24840, 'native_mesh_snapshots': 12,
                       'camera_subset_checks': 384}
    require(report['counts'] == expected_counts, 'Reported global counts differ from frozen scope')

    def check_binding(name, expected):
        nonlocal referenced_inputs_checked, receipt_only_inputs
        relative(name)
        if name in payload:
            require(digest(payload[name]) == expected, 'Returned input binding mismatch: ' + name)
        elif name in checkpoint['native_files']:
            require(checkpoint['native_files'][name] == expected, 'Native input receipt mismatch: ' + name)
            receipt_only_inputs += 1
            return
        else:
            require(name in checkpoint['files'], 'Unfrozen input binding: ' + name)
            require(sha(ordinary(prior, name)) == expected == checkpoint['files'][name], 'Prior input binding mismatch: ' + name)
        referenced_inputs_checked += 1

    for case, case_report, command in zip(plan['cases'], report['cases'], report['commands']):
        name = case['name']
        folder = case['work'] + '/'
        summary = read(returned, folder + 'measurements.json')
        proof = read(returned, folder + 'catalog_proof.json')
        supervision = read(returned, folder + 'supervision.json')
        observations = read(returned, folder + 'observations.json')
        assets = read(returned, folder + 'artifacts.json')['items']
        controls = read(returned, folder + 'native_controls.json')
        require(summary['schema'] == 'dancemotion.step68.native_measurement.v1'
                and summary['status'] == 'NEW_MOTION_NATIVE_EVIDENCE_WRITTEN', 'Native measurement schema/status differs')
        require(summary['case'] == proof['case'] == name, 'Wrong case binding')
        require(summary['blender_version'] == '5.0.1', 'Unexpected native Blender version')
        require(summary['source_frames'] == case['source_frames'], 'Native frame selection differs')
        require(summary['native_controls_sha256'] == sha(returned / folder / 'native_controls.json'), 'Native control hash differs')
        require(summary['surface_plan_sha256'] == proof['material_plan_sha256'] == sha(returned / folder / 'surface_plan.json'),
                'Material plan hash differs')
        require(case_report['native_measurement_sha256'] == sha(returned / folder / 'measurements.json'), 'Measurement hash differs')
        for key in ('simulation_steps', 'new_rgb_images_in_measurement_pass', 'measurement_added_camera_objects'):
            require(summary[key] == 0, 'Unexpected native operation: ' + key)
        for key in ('animation_rebuilt', 'native_scene_saved', 'learned_inference'):
            require(summary[key] is False, 'Unexpected native operation: ' + key)
        for binding, expected in summary['input_sha256'].items():
            check_binding(binding, expected)
        inspection = read(prior, case['inspection'])
        require(inspection['blend_file'] == case['blend'], 'Inspection native path differs')
        require(inspection['blend_sha256'] == checkpoint['native_files'][case['blend']], 'Inspection native hash receipt differs')
        for kind, old_capture in zip(('fixed', 'moving'), case_report['capture']):
            saved = read(prior, case[kind + '_report'])
            require(all(k in saved and saved[k] == v for k, v in old_capture.items()), 'Prior capture summary changed: ' + kind)
        require(controls['status'] == 'NATIVE_SURFACE_CONTROLS_VERIFIED' and controls['temporary_scene_removed'] is True,
                'Control result differs')
        require(controls['rendered_images'] == controls['simulation_steps'] == 0, 'Control operation differs')
        require(len(controls['cases']) == 7, 'Native control count differs')
        for row in controls['cases']:
            require(row['expected'] == row['observation']['classification'], 'Native control receipt disagrees')
            controls_checked += 1

        receipt = read(returned, folder + 'native_measurement.process.json')
        require(receipt == command, 'Child process receipt differs from report')
        expected_command = ['/usr/bin/blender', '--factory-startup', '--disable-autoexec', '-b', '-t', '2',
                            '--python-exit-code', '1', '--python', PREFIX + 'dm68_native.py', '--',
                            '--project', '/home/dflanag3/Projects/DanceMotion', '--case', name]
        require(command['command'] == expected_command, 'Unexpected native child command')
        require(command['returncode'] == 0 and command['child_exit_observed'] is True, 'Child exit not observed as successful')
        require(command['log'] == folder + 'native_measurement.log', 'Child log binding differs')
        require(command['elapsed_seconds'] >= summary['elapsed_seconds'] > 0, 'Native timing receipts inconsistent')
        log = payload[command['log']].decode()
        require(log.count('STEP68_NATIVE_CONTROLS case=' + name) == 1, 'Control log marker differs')
        require(log.count('STEP68_LOAD_EXISTING_ANIMATION_NO_RENDER case=' + name) == 1, 'Scene load log marker differs')
        require(log.count('NEW_MOTION_NATIVE_EVIDENCE_WRITTEN case=' + name) == 1, 'Completion log marker differs')
        require('Blender 5.0.1' in log and log.rstrip().endswith('Blender quit'), 'Native version/exit log marker differs')
        require('Traceback' not in log, 'Traceback in native log')
        expected_rows = [(str(i), str(frame)) for i, frame in enumerate(case['source_frames'], 1)]
        extract = re.findall(r'STEP68_EXTRACT_NATIVE_SAMPLE case=' + name + r' (\d+)/6 frame=(\d+) people=1', log)
        written = re.findall(r'STEP68_NATIVE_SAMPLE_WRITTEN case=' + name + r' (\d+)/6 frame=(\d+) views=5', log)
        require(extract == written == expected_rows, 'Native sample log sequence differs')
        query_logs = re.findall(r'STEP59_SURFACE_QUERIES frame=(\d+) camera=(\S+) points=(\d+)', log)
        require(query_logs == [(str(frame), camera, '414') for frame in case['source_frames'] for camera in sorted(case['camera_order'])],
                'Native per-camera query logs differ')

        require(proof['status'] == case_report['catalog_status'] == 'RECORDED_MOTION_SURFACE_CATALOG_VERIFIED',
                'Catalog status differs')
        require(proof['lineage_tokens'] == case_report['lineage_tokens'] == case['lineage_tokens'], 'Case lineage differs')
        require(proof['split_assignment'] == 'unassigned', 'Case split was promoted')
        require(proof['frame_count'] == proof['world_sample_count'] == len(case['source_frames']) == 6, 'World sample count differs')
        require(proof['observation_count'] == 30 and proof['stream_count'] == 5 and proof['subset_count'] == 192, 'Catalog budget differs')
        require(proof['material_sample_count'] == 414 and proof['material_queries'] == 12420
                and proof['joint_queries'] == 960 and proof['unique_timestamped_joint_targets'] == 192, 'Query budget differs')
        require(proof['surface_state_counts'] == case_report['counts']['surface_exposure_counts'], 'Exposure count summaries differ')
        require(sum(proof['surface_state_counts'].values()) == 12420, 'Exposure histograms do not conserve queries')
        require(proof['sensor_input_fields'] == ['height', 'observation_token', 'png_bytes', 'stream_token', 'timestamp_s', 'width']
                and proof['calibration_in_model_inputs'] is False, 'Observation input boundary differs')
        require(proof['episode_id'] not in all_episodes, 'Episode alias across scenes')
        all_episodes.add(proof['episode_id'])
        require(len(supervision['episodes']) == 1, 'Unexpected episode count')
        episode = supervision['episodes'][proof['episode_id']]
        require(episode['lineage_tokens'] == case['lineage_tokens'] and episode['split_assignment'] == 'unassigned', 'Supervision lineage/split differs')
        experiments = {x for x in case['lineage_tokens'] if x.startswith('experiment:')}
        require(len(experiments) == 2 and len(case['lineage_tokens']) == 3, 'Unexpected ancestry shape')
        common_lineage = experiments if common_lineage is None else common_lineage.intersection(experiments)
        ids = {row['id'] for row in observations['items']}
        require(len(ids) == 30 and not ids.intersection(all_obs), 'Observation alias across scenes')
        all_obs.update(ids)
        for asset in assets.values():
            check_binding(asset['path'], asset['sha256'])
            asset_checks += 1
            if asset['kind'] == 'rgb_image':
                png_paths.add(asset['path'])

        require(len(summary['samples']) == len(proof['frames']) == 6, 'Sample evidence count differs')
        for index, (sample, frame_proof) in enumerate(zip(summary['samples'], proof['frames'])):
            frame = case['source_frames'][index]
            time = case['timestamps_seconds'][index]
            require(sample['source_frame'] == frame_proof['source_frame'] == frame, 'Frame binding differs')
            require(sample['time_seconds'] == frame_proof['timestamp_s'] == time, 'Clock binding differs')
            require(sample['world_sample_id'] == frame_proof['world_sample_id'], 'World identity differs')
            require(sample['world_sample_id'] not in all_worlds, 'World alias across samples or scenes')
            all_worlds.add(sample['world_sample_id'])
            require(sample['snapshot_before'] == sample['snapshot_after'], 'Native scene snapshot changed')
            for kind in ('evidence', 'mesh'):
                check_binding(sample[kind + '_file'], sample[kind + '_sha256'])
            evidence = read(returned, sample['evidence_file'])
            require(evidence['source_frame'] == frame and evidence['time_seconds'] == time
                    and evidence['world_sample_id'] == sample['world_sample_id'], 'Evidence identity differs')
            evidence_cameras = {view['camera_id'] for view in evidence['views'].values()}
            require(len(evidence['views']) == len(evidence_cameras) == 5
                    and evidence_cameras == set(sample['camera_domains']) == set(case['camera_order']),
                    'View camera inventory differs')
            for view_id, view in evidence['views'].items():
                require(supervision['bindings'][view['observation_id']]['view_id'] == view_id,
                        'Evidence view/observation identity differs')
            for domain in sample['camera_domains'].values():
                require(domain['relation'] == 'full' and domain['body_geometry_in_view'] is True, 'Returned full-body framing receipt differs')
                domains_full += 1

        audit_cases.append({'name': name, 'frames': case['source_frames'], 'images_referenced': 30,
                            'copied_mesh_files': 6, 'view_evidence_files': 6,
                            'input_bindings': len(summary['input_sha256']),
                            'native_file_bytes_checked': False,
                            'native_file_receipt_matches_prior_inspection': True,
                            'native_child_command_and_exit_receipts_consistent': True,
                            'native_query_log_rows': len(query_logs),
                            'native_child_elapsed_seconds': command['elapsed_seconds'],
                            'lineage_tokens': case['lineage_tokens'],
                            'surface_state_counts': proof['surface_state_counts']})

    require(len(common_lineage) == 2 and len(all_episodes) == 2, 'Related family distinction differs')
    require(len(all_worlds) == 12 and len(all_obs) == len(png_paths) == 60, 'Global identity/image cardinality differs')
    require(report['elapsed_seconds'] >= sum(command['elapsed_seconds'] for command in report['commands']), 'Total timing receipt inconsistent')
    require(gzip_json_files == 12, 'Copied mesh archive count differs')

    result = {
        'schema': 'dancemotion.step68.return_handoff_audit.v1',
        'status': 'STEP68_RETURN_HANDOFF_AUDITED',
        'audit_script_sha256': sha(Path(__file__)),
        'return_zip': zip_stats,
        'issued_zip': issued_stats,
        'archive': {'ordinary_unique_members': len(payload), 'manifest_payload_hashes_checked': len(manifest['files']),
                    'crc_passed': True, 'extracted_copy_exact': True,
                    'strict_json_files': json_files, 'strict_gzip_json_files': gzip_json_files},
        'package': {'files_exact_to_issued_archive': len(issued), 'hashed_manifest_entries': len(package_hashes),
                    'source_migrations': 0},
        'bindings': {'reported_output_hashes_checked': len(report['output_sha256']),
                     'prior_checkpoint_ordinary_files_checked': len(checkpoint['files']),
                     'reported_scientific_source_hashes_checked': len(report['scientific_source_sha256']),
                     'original_png_files_checked': len(png_paths),
                     'original_png_bytes': sum(ordinary(prior, p).stat().st_size for p in png_paths),
                     'native_file_hash_receipts_checked': len(checkpoint['native_files']),
                     'native_file_bytes_checked': 0,
                     'measurement_and_asset_binding_checks_with_bytes': referenced_inputs_checked,
                     'measurement_binding_checks_receipt_only': receipt_only_inputs,
                     'artifact_registry_bindings_checked': asset_checks,
                     'frozen_plan_exact_to_issued_preflight': True},
        'receipts': {'native_child_count': len(report['commands']), 'all_observed_exit_zero': True,
                     'native_control_cases_consistent': controls_checked, 'full_framing_view_receipts': domains_full,
                     'scene_before_after_snapshots_equal': True, 'report_elapsed_seconds': report['elapsed_seconds']},
        'counts': expected_counts,
        'cases': audit_cases,
        'source_episodes': 2,
        'related_source_groups': 1,
        'split_assignment': 'unassigned',
        'training_approved': False,
        'step67_user_visual_review': 'pending_user_observations',
        'step68_user_visual_review': 'pending_user_observations',
        'findings': [],
        'scope_limits': [
            'This audit rehashes actual returned files and genuine prior input copies, not the live user filesystem.',
            'The two original .blend files are absent. Their bound hashes agree with prior native inspection receipts; their bytes were not opened or substituted.',
            'Native process exits, control outcomes and framing are checked as returned receipts. This audit does not rerun Blender.',
            'This handoff audit checks evidence bindings and counts, not ray/geometry correctness. Geometry/ray recomputation is a separate audit.',
            'Report flags for zero new rendering, physics and source changes are consistent with the exact issued program and receipts, not independent monitoring of the user machine.',
            'No visual approval, learned performance, training approval or independent train/test grouping is inferred.'
        ],
    }
    raw = encoded(result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        require(args.output.read_bytes() == raw, 'Existing audit output differs; preserve it')
    else:
        with args.output.open('xb') as stream:
            stream.write(raw)
    print(json.dumps({'status': result['status'], 'audit': str(args.output), 'sha256': digest(raw),
                      'members': len(payload), 'issued_package_files_exact': len(issued),
                      'prior_ordinary_files': len(checkpoint['files']), 'native_files_receipt_only': 2,
                      'findings': result['findings']}, sort_keys=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=ROOT / 'upload/exposure_step68_return.zip')
    parser.add_argument('--returned', type=Path, default=ROOT / 'work/step68_return')
    parser.add_argument('--prior', type=Path, default=ROOT / 'work/step68_test_project')
    parser.add_argument('--issued', type=Path, default=ROOT / 'artifacts/DanceMotion-Step68-New-Motion-Exposure.zip')
    parser.add_argument('--step67-archive', type=Path, default=ROOT / 'upload/motion_step67_return.zip')
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent / 'audit.json')
    main(parser.parse_args())
