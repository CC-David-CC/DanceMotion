#!/usr/bin/env python3
"""Read-only Step67 archive, release, migration, lineage and command audit.

Uses only the standard library. Native readback reports are checked as supplied
receipts; absent .blend files and the user's live filesystem are not inspected.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import stat
import traceback
from zipfile import ZipFile

PACKAGE = 'tools/motion_step67/'
WORK = 'data/motion_step67/'
RELEASE_SHA = 'baf72ebd2fad12764984b16c79ac6051080e4f900cadfa4a24723ec48980b652'
RETURN_SHA = 'df78b6cfb78274211094a808140007e4072d52732d39f71899df7073dddb8e53'
CASES = ('synchronous', 'cross_phase')
FIXED = ['room_NE', 'room_NW', 'room_SW', 'room_SE']
MOVING = ['camera_sweep_001']


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def strict_json(raw):
    def pairs(items):
        value = {}
        for key, child in items:
            require(key not in value, 'Duplicate JSON key: ' + key)
            value[key] = child
        return value
    def bad(value):
        raise ValueError('Nonfinite JSON constant: ' + value)
    value = json.loads(raw, object_pairs_hook=pairs, parse_constant=bad)
    def walk(item):
        if isinstance(item, float):
            require(math.isfinite(item), 'Nonfinite JSON number')
        elif isinstance(item, dict):
            for child in item.values():
                walk(child)
        elif isinstance(item, list):
            for child in item:
                walk(child)
    walk(value)
    return value


def ordinary(name):
    require(isinstance(name, str) and name and '\\' not in name and '\0' not in name,
            'Invalid archive/project path')
    path = PurePosixPath(name)
    require(not path.is_absolute() and all(p not in ('', '.', '..') for p in name.split('/')),
            'Unsafe archive/project path: ' + name)
    return name


def inventory(archive):
    names = archive.namelist()
    require(len(names) == len(set(names)), 'Duplicate ZIP entries')
    for info in archive.infolist():
        ordinary(info.filename)
        mode = stat.S_IFMT(info.external_attr >> 16)
        require(not info.is_dir() and mode in (0, stat.S_IFREG), 'Non-ordinary ZIP entry: ' + info.filename)
        require(not info.flag_bits & 1, 'Encrypted ZIP entry')
    require(archive.testzip() is None, 'ZIP CRC check failed')
    return set(names)


def actual_prior(root, relative):
    ordinary(relative)
    path = root.resolve()
    for part in relative.split('/'):
        path /= part
        require(not path.is_symlink(), 'Symlink prior input: ' + relative)
    require(path.is_file(), 'Missing prior input: ' + relative)
    return path.read_bytes()


def audit(args, out):
    archives = {name: Path(getattr(args, name)) for name in
                ('return_zip', 'release_zip', 'prior_step66_zip', 'prior_step65_zip')}
    archive_hashes = {name: digest(path.read_bytes()) for name, path in archives.items()}
    require(archive_hashes['return_zip'] == RETURN_SHA, 'Different Step67 upload')
    require(archive_hashes['release_zip'] == RELEASE_SHA, 'Different released Step67 package')
    out['artifacts'] = {name: {'path': str(path), 'bytes': path.stat().st_size,
                             'sha256': archive_hashes[name]} for name, path in archives.items()}
    with ExitStack() as stack:
        returned, released, previous66, previous65 = [stack.enter_context(ZipFile(archives[name]))
            for name in ('return_zip', 'release_zip', 'prior_step66_zip', 'prior_step65_zip')]
        names, release_names = inventory(returned), inventory(released)
        raw = {name: returned.read(name) for name in names}
        hashes = {name: digest(value) for name, value in raw.items()}
        docs = {name: strict_json(value) for name, value in raw.items() if name.endswith('.json')}
        get = docs.__getitem__
        manifest = get('return_manifest.json')
        require(manifest['schema'] == 'dancemotion.step67.return.v1', 'Wrong return schema')
        require(set(manifest['files']) | {'return_manifest.json'} == names, 'Return inventory mismatch')
        require(all(hashes[name] == expected for name, expected in manifest['files'].items()), 'Return member hash mismatch')
        release_manifest = strict_json(released.read('SHA256SUMS.json'))
        require(set(release_manifest) | {'SHA256SUMS.json'} == release_names, 'Release inventory mismatch')
        for name in release_names:
            value = released.read(name)
            require(raw[PACKAGE + name] == value, 'Returned package differs from release: ' + name)
            if name != 'SHA256SUMS.json':
                require(digest(value) == release_manifest[name], 'Released package hash mismatch')
        require({n.removeprefix(PACKAGE) for n in names if n.startswith(PACKAGE)} == release_names,
                'Unexpected returned package files')
        out['archive'] = {'members': len(names), 'payload_hashes_checked': len(manifest['files']),
                          'strict_json_documents_checked': len(docs), 'crc_verified': True,
                          'ordinary_unique_entries': True, 'released_package_files_byte_equal': len(release_names)}

        report, plan = get(WORK + 'report.json'), get(WORK + 'plan.json')
        migration, checkpoint = get(PACKAGE + 'migration.json'), get(PACKAGE + 'checkpoint.json')
        before = checkpoint['files']
        after = {**before, **{name: row['after'] for name, row in migration['files'].items()}}
        require(report['schema'] == 'dancemotion.step67.new_motion_atlas_verification.v1'
                and report['status'] == 'NEW_MOTION_FIVE_CAMERA_ATLAS_VERIFIED', 'Wrong completion report')
        require(report['checkpoint_sha256'] == after and report['package_sha256'] == release_manifest,
                'Reported checkpoint/package bindings differ')
        require(report['checkpoint_files_unchanged_after_declared_migration'] is True, 'Missing unchanged-input receipt')
        require(manifest['prior_files_referenced_not_duplicated'] == {n: h for n, h in after.items() if n not in hashes},
                'Prior-reference hash map differs')
        prior_hashes = {}
        for name, expected in before.items():
            root = args.legacy_project if name in migration['files'] else args.prior_project
            prior_hashes[name] = digest(actual_prior(root, name))
            require(prior_hashes[name] == expected, 'Recovered genuine prior input differs: ' + name)
            if name in hashes:
                require(hashes[name] == after[name], 'Returned current input differs: ' + name)
        require(all(after.get(name) == value for name, value in report['scientific_source_sha256'].items()),
                'Undeclared/changed reported runtime source')
        out['inputs'] = {'frozen_input_count': len(after), 'returned_file_bytes_checked': sum(n in hashes for n in after),
                         'omitted_user_files_hash_receipts_matched': sum(n not in hashes for n in after),
                         'genuine_prior_file_bytes_checked': len(prior_hashes),
                         'reported_imported_source_hashes_matched': len(report['scientific_source_sha256']),
                         'before_sha256': prior_hashes, 'after_sha256': after,
                         'remote_live_filesystem_inspected': False}

        installation = get('data/step67_recording_installation.json')
        require(installation['schema'] == 'dancemotion.step67.recording_installation.v1'
                and installation['migration'] == migration and installation['historical_reports_rewritten'] is False,
                'Migration receipt differs')
        require(set(migration['files']) == {'src/recorded_motion.py', 'tools/capture_step40/dependencies.json',
                    'tools/crowd_step65/dm65_catalog.py', 'tools/crowd_step65/SHA256SUMS.json'}, 'Unexpected migration scope')
        require(report['runtime_sources_replaced'] == sorted(migration['files']), 'Replaced-source declaration differs')
        backups = {}
        for name, row in migration['files'].items():
            original, payload = released.read(row['fixture']), released.read(row['payload'])
            backup = ordinary(installation['backup_directory'] + '/' + name)
            require(digest(original) == row['before'] == before[name] and digest(payload) == row['after'], 'Migration definition hash differs')
            require(raw[backup] == original == actual_prior(args.legacy_project, name), 'Original backup differs: ' + name)
            require(raw[name] == payload, 'Installed migrated bytes differ: ' + name)
            if name in previous65.namelist():
                require(previous65.read(name) == original, 'Backup differs from actual Step65 archive: ' + name)
            backups[name] = {'backup': backup, 'before': row['before'], 'after': row['after']}
        require(installation['preflight'] == get(WORK + 'preflight.json'), 'Installation preflight differs')
        require(raw[WORK + 'preflight.json'] == released.read('evidence/cold_source_preflight.json'), 'Actual cold preflight differs from release evidence')
        require(raw[WORK + 'step66_acceptance.json'] == released.read('evidence/step66_acceptance.json'), 'Prior acceptance changed')
        require(plan == strict_json(released.read('evidence/actual_source_plan.json')), 'Returned plan differs from independently released plan')
        require(hashes[WORK + 'plan.json'] == installation['preflight']['plan_sha256'], 'Plan hash differs')
        out['migration'] = {'files': backups, 'exact_original_backups': 4, 'exact_installed_payloads': 4,
                            'preflight_byte_equal_released_evidence': True, 'plan_equal_released_plan': True}

        acceptance = get(WORK + 'step66_acceptance.json')
        require(archive_hashes['prior_step66_zip'] == acceptance['source_zip_sha256'], 'Previous Step66 archive differs')
        previous_matches = []
        for name in after:
            if name in names and name.startswith('data/mujoco_step66/'):
                require(raw[name] == previous66.read(name), 'Returned source changed since Step66: ' + name)
                previous_matches.append(name)
        source, parent = get('data/mujoco_step66/report.json'), get('data/mujoco_step50/report.json')
        source_hash, parent_hash = hashes['data/mujoco_step66/report.json'], hashes['data/mujoco_step50/report.json']
        require(report['source_report_sha256'] == plan['source_report_sha256'] == source_hash == acceptance['source_report_sha256'], 'Source report binding differs')
        require(report['ancestor_report_sha256'] == plan['ancestor_report_sha256'] == parent_hash == source['parent_report_sha256'] == source['plan']['parent_report_sha256'], 'Parent report binding differs')
        require(source['input_sha256']['data/mujoco_step50/report.json'] == parent_hash, 'Parent input receipt missing')
        for doc in (plan, report):
            require(doc['split_assignment'] == 'unassigned' and doc['related_source_groups'] == 1 and doc['learned_inference'] is False, 'Data/learning scope changed')
        require(report['training_data_approved'] is False and report['visual_review'] == 'pending_for_new_step67_images'
                and report['simulation_steps'] == plan['new_simulation_steps'] == 0, 'Unjustified acceptance or new simulation claim')
        out['prior_lineage'] = {'step66_files_byte_equal_previous_return': previous_matches,
                               'source_report_sha256': source_hash, 'ancestor_report_sha256': parent_hash,
                               'split_assignment': 'unassigned', 'related_source_groups': 1,
                               'new_step67_user_visual_approval_recorded': False}

        commands = report['commands']
        require(len(commands) == 12 and len({c['log'] for c in commands}) == 12, 'Expected twelve distinct child executions')
        python, blender = commands[0]['command'][0], commands[1]['command'][0]
        require(Path(python).name == 'python3' and Path(blender).name == 'blender', 'Unexpected executable name')
        runtime_root = '/home/dflanag3/Projects/DanceMotion'
        blender_prefix = [blender, '--factory-startup', '--disable-autoexec', '-b', '-t', '2', '--python-exit-code', '1', '--python']
        cases, expected_commands, image_paths, omitted_blends = [], [], set(), {}
        previous_impl = strict_json(previous65.read('data/capture_step65_fixed/annotations.json'))['implementation_sha256']
        expected_impl = {**previous_impl, 'dependencies.json': migration['files']['tools/capture_step40/dependencies.json']['after']}
        for case_index, case in enumerate(plan['cases']):
            name, paths = case['name'], case['paths']
            require(name == CASES[case_index], 'Case order differs')
            aggregate = report['cases'][case_index]
            require(aggregate['name'] == name and aggregate['trial'] == case['trial'], 'Case report differs')
            for key, value in (('request', case['instances_request']), ('selection', case['selection'])):
                require(get(paths[key]) == value, 'Published frozen case input differs: ' + key)
            require(case['selection'] == get(PACKAGE + 'selection.json')[case['trial'].removesuffix('_1000hz')], 'Frozen witness selection changed')
            clip, imported, native = [get(paths[k]) for k in ('source', 'import', 'inspection')]
            descriptor = next(iter(clip['motion']['recordings'].values()))
            require(len(clip['motion']['recordings']) == 1 and descriptor == case['source_recording'], 'Canonical recording descriptor differs')
            lineage = descriptor['source_lineage']
            require(lineage == {'schema': 'dancemotion.recorded_source_lineage.v1', 'ancestor_reports':
                    [{'source_report': 'data/mujoco_step50/report.json', 'source_report_sha256': parent_hash}],
                    'split_assignment': 'unassigned'}, 'Ancestor lineage differs')
            tokens = sorted(['experiment:' + source_hash, 'experiment:' + parent_hash, 'recording:' + descriptor['canonical_sha256']])
            identity = get(WORK + name + '_capture_identity.json')
            require(case['lineage_tokens'] == aggregate['lineage_tokens'] == identity['lineage_tokens'] == tokens, 'Lineage tokens lost across capture')
            require(identity['split_assignment'] == case['split_assignment'] == 'unassigned', 'Unexpected split assignment')
            require(imported['scene_sha256'] == native['source_sha256'] == hashes[paths['source']]
                    and imported['instance_request_sha256'] == hashes[paths['request']], 'Imported/native source binding differs')
            require(imported['inputs_unchanged'] is True and imported['simulation_steps_performed'] == 0, 'Import changed scope')
            require(all(imported[k] == v for k, v in native['recorded_motion'].items()), 'Native importer receipt differs')
            require(native['status'] == 'INSPECTION_SCENE_VERIFIED' and native['verified_after_native_file_reopen'] is True
                    and native['native_file_unchanged_during_readback'] is True and native['blender_version'] == '5.0.1', 'Native readback receipt incomplete')
            require(native['blend_file'] == paths['blend'] and native['blend_sha256'] == aggregate['native_scene_sha256']
                    and paths['blend'] not in names, 'Native scene receipt binding differs')
            omitted_blends[paths['blend']] = native['blend_sha256']
            for key in ('source_samples', 'person_states_checked'):
                require(native[key] == 1401, 'Native full saved-state count differs')
            require(native['fixed_cameras'] == strict_json(actual_prior(args.prior_project, 'data/physics_step52_inspection_report.json'))['fixed_cameras'], 'Fixed camera metadata changed')
            for relative, expected in imported['input_sha256'].items():
                require(hashes.get(relative, after.get(relative)) == expected, 'Imported input receipt differs: ' + relative)

            expected_commands += [([python, '-B', 'src/recorded_motion.py', '--instances', paths['request'], '--output-name', Path(paths['source']).stem], name + '_import.log', 'RECORDED_INSTANCES_SOURCE_VERIFIED'),
                (blender_prefix + ['src/inspection_scene.py', '--', paths['source'], '--output-name', Path(paths['blend']).stem, '--viewport-shading', 'rendered'], name + '_inspection.log', 'INSPECTION_SCENE_VERIFIED')]
            documents = {}
            capture_summary = {}
            for partition, cameras in (('fixed', FIXED), ('moving', MOVING)):
                base = 'data/' + paths[partition + '_capture']
                ann_path = base + '/annotations.json'
                annotation, captured = get(ann_path), get(base + '/report.json')
                documents[ann_path] = annotation
                expected_status = 'FIXED_CAMERA_SMOKE_VERIFIED' if partition == 'fixed' else 'SAMPLED_CAMERA_SMOKE_VERIFIED'
                require(captured['status'] == expected_status and captured['inputs_unchanged'] is True,
                        'Capture verification receipt failed')
                require(captured['annotations_sha256'] == hashes[ann_path] and captured['annotations_file'] == ann_path,
                        'Separate capture verifier annotation binding differs')
                require(all(captured[k] == v for k, v in aggregate['captures'][partition].items()), 'Aggregate capture receipt differs')
                require(annotation['selected_source_frames'] == captured['source_frames'] == case['selected_source_frames']
                        and captured['recorded_times_seconds'] == case['selected_timestamps_seconds'], 'Selected frame/time changed')
                require(annotation['camera_order'] == captured['cameras'] == cameras and len(annotation['images']) == 6 * len(cameras), 'View partition/count differs')
                require(annotation['simulation_steps_performed'] == 0 and annotation['animation_rebuilt'] is False
                        and annotation['native_scene_saved'] is False and captured['visibility_evaluated'] is False, 'Capture scope changed')
                require(annotation['implementation_sha256'] == expected_impl, 'Capture implementation differs from accepted Step65 except declared dependency migration')
                for relative, expected in annotation['input_sha256'].items():
                    require(hashes.get(relative, after.get(relative, omitted_blends.get(relative))) == expected,
                            'Capture input receipt differs: ' + relative)
                preview = annotation['preview']
                require(preview == captured['preview'] and hashes[preview['path']] == preview['sha256'], 'Preview file binding differs')
                for image in annotation['images']:
                    ordinary(image['path'])
                    require(image['path'] not in image_paths, 'Duplicate image path')
                    image_paths.add(image['path'])
                    require(hashes[image['path']] == image['file']['sha256'] and len(raw[image['path']]) == image['file']['bytes'], 'Image byte binding differs')
                command = blender_prefix + ['tools/capture_step40/capture.py', '--', '--project', runtime_root,
                    '--inspection-report', paths['inspection'], '--schedule', paths[partition + '_schedule'], '--output-name', paths[partition + '_capture']]
                if partition == 'moving':
                    command += ['--camera-request', paths['camera_request']]
                expected_commands += [(command, name + '_' + partition + '_capture.log', 'FIXED_CAMERA_CAPTURE_RENDERED' if partition == 'fixed' else 'DECLARED_CAMERA_CAPTURE_RENDERED'),
                    ([python, '-B', 'tools/capture_step40/verify.py', '--project', runtime_root, '--output-name', paths[partition + '_capture']], name + '_' + partition + '_verify.log', expected_status)]
                capture_summary[partition] = {'images': captured['images'], 'projection_checks': captured['image_joint_projection_checks'],
                    'maximum_native_projection_error_px_as_reported': captured['maximum_native_projection_error_px']}
            require(len(identity['frames']) == 6 and identity['camera_ids'] == sorted(FIXED + MOVING), 'Identity grid differs')
            for frame, frame_id, timestamp in zip(identity['frames'], case['selected_source_frames'], case['selected_timestamps_seconds']):
                require(frame['source_frame'] == frame_id and frame['exact_time_seconds'] == timestamp
                        and sorted(v['camera_id'] for v in frame['views']) == sorted(FIXED + MOVING), 'Identity frame/time/view grid differs')
                for view in frame['views']:
                    image = documents[view['annotation_path']]['images'][view['image_index']]
                    require((image['source_frame'], image['time_seconds'], image['camera_id']) == (frame_id, timestamp, view['camera_id']), 'Identity image pointer differs')
            cases.append({'name': name, 'trial': case['trial'], 'lineage_tokens': tokens, 'captures': capture_summary,
                          'native_saved_states_per_readback_receipt': native['source_samples']})
        for observed, (command, log_name, marker) in zip(commands, expected_commands):
            require(observed['command'] == command and observed['log'] == WORK + log_name, 'Executed command differs from released workflow')
            require(observed['returncode'] == 0 and observed['child_exit_observed'] is True
                    and 0 <= observed['elapsed_seconds'] <= report['elapsed_seconds'], 'Child completion receipt failed')
            require(get(WORK + log_name.removesuffix('.log') + '.process.json') == observed, 'Standalone process receipt differs')
            require(marker in raw[observed['log']].decode('utf-8'), 'Expected completion marker absent from command log')
        require(len(image_paths) == report['images'] == plan['expected_images'] == 60, 'Image count differs')
        require({n for n in names if n.endswith('.png')} == image_paths, 'Image inventory differs')
        require(report['joint_projection_checks'] == sum(c['captures'][p]['projection_checks'] for c in cases for p in ('fixed', 'moving')) == 1920,
                'Projection count aggregate differs')
        require(report['unique_timestamped_joint_targets'] == plan['expected_unique_timestamped_joint_targets'] == 384, 'Target count receipt differs')
        require(not any(n.endswith('.blend') or n.endswith('/failure.json') for n in names), 'Unexpected native binary/failure artifact')
        out['workflow'] = {'commands_exactly_matched': len(commands), 'standalone_process_receipts_equal_report': 12,
                           'all_child_exits_zero_and_observed': True, 'log_completion_markers_checked': 12,
                           'image_files_hash_and_size_checked': len(image_paths), 'cases': cases,
                           'native_scene_hashes_receipts_only': omitted_blends,
                           'new_simulation_steps_as_declared': 0, 'training_data_approved': False}
    require(all(digest(path.read_bytes()) == archive_hashes[name] for name, path in archives.items()), 'An input archive changed during audit')
    out['input_archives_unchanged'] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--return-zip', type=Path, default=Path('upload/motion_step67_return.zip'))
    parser.add_argument('--release-zip', type=Path, default=Path('artifacts/DanceMotion-Step67-New-Motion-Capture.zip'))
    parser.add_argument('--prior-step66-zip', type=Path, default=Path('upload/mujoco_step66_return.zip'))
    parser.add_argument('--prior-step65-zip', type=Path, default=Path('upload/crowd_step65_return.zip'))
    parser.add_argument('--prior-project', type=Path, default=Path('work/step67_test_project'))
    parser.add_argument('--legacy-project', type=Path, default=Path('work/step65_test_project'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists() and not args.output.is_symlink(), 'Output must be new')
    out = {'schema': 'dancemotion.step67.return_handoff_audit.v1', 'passed': False,
           'audit_program_sha256': digest(Path(__file__).read_bytes()),
           'scope': 'Read-only archive/release/source-migration/lineage/command consistency audit of actual returned bytes and genuine previously accepted input files.',
           'limitations': ['No native engine rerun; excluded .blend bytes were not independently read or reopened.',
                           'Supplied native reports are execution receipts, not cryptographic proof of an untrusted renderer.',
                           '42 omitted checkpoint files are compared through recorded hashes and known prior bytes, not the user live filesystem.',
                           'No image-content/visual-quality acceptance or independent projection/geometry recomputation in this audit.',
                           'No dense physics rescoring, visibility, learned perception, tracking or training approval.']}
    try:
        audit(args, out)
        out['passed'] = True
    except Exception as error:
        out['error'] = {'type': type(error).__name__, 'message': str(error), 'traceback': traceback.format_exc()}
    with args.output.open('x') as stream:
        json.dump(out, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'passed': out['passed'], 'output': str(args.output), 'sha256': digest(args.output.read_bytes()),
                      'error': out.get('error', {}).get('message')}, sort_keys=True))
    return 0 if out['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
