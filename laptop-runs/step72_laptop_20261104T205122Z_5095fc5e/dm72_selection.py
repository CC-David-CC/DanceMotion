"""Freeze original-frame coverage using the accepted DanceMotion FK.

One sampler extends Step63's root-relative joint RMS farthest-point rule with
an explicit set of required original frames. It reads complete hash-bound
physical recordings; it never edits motion, uses a learner, or creates images.
The experiment roles below do not change the inherited unassigned source-family
split. All four scene instances use the same constant XY placement.
"""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys


SCHEMA = 'dancemotion.step72.coverage_selection.v1'
FK_PATH = 'src/kinematics.py'
FK_SHA256 = '79be92e3f0080e7178fafc04d4e8864f99c0117138dbb3ac25090f93466551ec'
REPORTS = {
    'data/mujoco_step50/report.json': '70eb372f6cd85dd814775eee3bdd7b6f92827b76006a122414aeb5c38c155bd9',
    'data/mujoco_step66/report.json': '25355fafa2683227e8fe953dcf6b9198f5e90101de5995ea7ad08f06fa828e9d',
}
CASE_SPECS = {
    'synchronous': {
        'role': 'train', 'source_report': 'data/mujoco_step66/report.json',
        'trial': 'synchronous_arms_1000hz', 'count': 32, 'first_eligible_frame': 1,
        'required_frames': [1, 251, 351, 551, 901, 1401], 'narrow_frames': [251, 551],
    },
    'cross_phase': {
        'role': 'train', 'source_report': 'data/mujoco_step66/report.json',
        'trial': 'cross_phase_arms_1000hz', 'count': 32, 'first_eligible_frame': 1,
        'required_frames': [1, 351, 412, 551, 901, 1401], 'narrow_frames': [412, 551],
    },
    'left': {
        'role': 'reserved', 'source_report': 'data/mujoco_step50/report.json',
        'trial': 'whole_left_1000hz', 'count': 16, 'first_eligible_frame': 301,
        'required_frames': [301], 'narrow_frames': [],
    },
    'right': {
        'role': 'reserved', 'source_report': 'data/mujoco_step50/report.json',
        'trial': 'whole_right_1000hz', 'count': 16, 'first_eligible_frame': 301,
        'required_frames': [301], 'narrow_frames': [],
    },
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def read_bound(project, relative, expected):
    project = Path(project).resolve()
    path = (project / relative).resolve()
    require(path.is_relative_to(project) and path.is_file(), 'Missing bound source: ' + relative)
    raw = path.read_bytes()
    require(sha(raw) == expected, 'Source hash changed: ' + relative)
    return raw


def _rms(values):
    # Same scaled summation as the accepted Step63 metric.
    scale = max(values)
    if scale == 0:
        return 0.0
    return scale * math.sqrt(math.fsum((value / scale) ** 2 for value in values) / len(values))


def pose_distance(left, right):
    return _rms(tuple(math.dist(a, b) for a, b in zip(left, right)))


def summary(values):
    ordered = sorted(values)
    require(bool(ordered), 'Empty coverage distribution')
    result = {'count': len(ordered), 'min': ordered[0],
              'mean': math.fsum(value / len(ordered) for value in ordered),
              'rms': _rms(ordered), 'max': ordered[-1]}
    for label, fraction in (('p50', .5), ('p90', .9), ('p95', .95), ('p99', .99)):
        result[label] = ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]
    return result


def select_frames(samples, count, required_frames):
    """Return one deterministic selection; samples are validated original rows.

Each row contains source_frame, time_seconds, and coordinates for all32joints
in sorted joint-name order after subtracting only its own pelvis translation.
Required frames enter together before greedy additions. Exact distance ties
choose the earliest unselected source frame. Zero novelty is retained honestly.
"""
    require(type(count) is int and 1 <= len(required_frames) <= count <= len(samples),
            'Invalid selection count/required-frame set')
    frames = [row['source_frame'] for row in samples]
    require(frames == sorted(set(frames)), 'Samples must have unique increasing source frames')
    require(len(required_frames) == len(set(required_frames)), 'Duplicate required frame')
    by_frame = {frame: i for i, frame in enumerate(frames)}
    require(set(required_frames) <= set(by_frame), 'Required frame is outside the candidate pool')
    selected = sorted(by_frame[frame] for frame in required_frames)
    chosen = set(selected)
    distances = [min(pose_distance(row['coordinates'], samples[i]['coordinates']) for i in selected)
                 for row in samples]
    order = [{'source_frame': frames[i], 'reason': 'required original frame', 'novelty_rms_m': None}
             for i in selected]
    while len(selected) < count:
        i = max((i for i in range(len(samples)) if i not in chosen),
                key=lambda i: (distances[i], -frames[i]))
        order.append({'source_frame': frames[i], 'reason': 'maximum nearest root-relative RMS',
                      'novelty_rms_m': distances[i]})
        selected.append(i)
        chosen.add(i)
        distances = [min(old, pose_distance(row['coordinates'], samples[i]['coordinates']))
                     for old, row in zip(distances, samples)]
    return sorted(frames[i] for i in selected), order, summary(distances)


def _load(project):
    raw_fk = read_bound(project, FK_PATH, FK_SHA256)
    module_name = '_dancemotion_step72_bound_kinematics'
    spec = importlib.util.spec_from_file_location(module_name, Path(project).resolve() / FK_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    require(sha((Path(project) / FK_PATH).read_bytes()) == sha(raw_fk), 'FK changed while loading')
    rig = module.make_dancer()
    names = tuple(sorted(rig.order))
    require(len(names) == 32 and rig.root == 'pelvis', 'Unexpected canonical rig')
    reports = {path: json.loads(read_bound(project, path, digest)) for path, digest in REPORTS.items()}
    require(reports['data/mujoco_step50/report.json']['outcome']['passed'] is True
            and reports['data/mujoco_step66/report.json']['outcome']['passed'] is True,
            'Physical qualification is absent')
    require(reports['data/mujoco_step66/report.json']['parent_report_sha256'] == REPORTS['data/mujoco_step50/report.json'],
            'Step66 source ancestry changed')
    inputs = {FK_PATH: FK_SHA256, **REPORTS}
    result = {}
    for case, declaration in CASE_SPECS.items():
        report_path = declaration['source_report']
        report = reports[report_path]
        trials = [trial for trial in report['trials'] if trial['label'] == declaration['trial']]
        require(len(trials) == 1, 'Expected one bound trial: ' + case)
        trial = trials[0]
        require(trial['completed'] is True and trial['motion_verdict']['passed'] is True
                and trial['timestep_s'] == .001 and trial['integration_steps'] == 14000,
                'Trial is not the declared qualified complete 1000Hz recording: ' + case)
        relative = str(Path(report_path).parent / (declaration['trial'] + '_canonical.jsonl.gz'))
        digest = trial['canonical_sha256']
        raw = read_bound(project, relative, digest)
        inputs[relative] = digest
        records = [json.loads(line) for line in gzip.decompress(raw).splitlines()]
        require(len(records) == 1401, 'Expected all1401 original canonical samples')
        samples = []
        previous_time = -math.inf
        for i, record in enumerate(records):
            t = record['time_seconds']
            person = record['person']
            require(type(t) in (int, float) and math.isfinite(t) and previous_time < t
                    and abs(t - i / 100) <= 1e-8, 'Invalid original sample clock')
            previous_time = t
            require(set(person['local_rotations']) == set(names), 'Canonical joint inventory changed')
            root = person['root_position']
            require(len(root) == 3 and all(type(v) in (int, float) and math.isfinite(v) for v in root),
                    'Invalid recorded root')
            world, _ = rig.forward(person['local_rotations'], root)
            coordinates = tuple(tuple(world[name][axis] - root[axis] for axis in range(3)) for name in names)
            require(all(math.isfinite(x) for point in coordinates for x in point), 'Nonfinite FK output')
            samples.append({'source_frame': i + 1, 'time_seconds': t, 'coordinates': coordinates,
                            'canonical_person_sha256': sha(encoded(person))})
        ancestors = [] if report_path == 'data/mujoco_step50/report.json' else [
            {'source_report': 'data/mujoco_step50/report.json', 'source_report_sha256': REPORTS['data/mujoco_step50/report.json']}]
        result[case] = {'samples': samples, 'canonical_file': relative, 'canonical_sha256': digest,
                        'ancestor_reports': ancestors}
    return names, inputs, result


def build_selection(project):
    """Return (frozen selection, descriptive audit) from exact project inputs."""
    names, inputs, records = _load(project)
    cases, selection_evidence = {}, {}
    for case, declaration in CASE_SPECS.items():
        record = records[case]
        candidates = [sample for sample in record['samples']
                      if sample['source_frame'] >= declaration['first_eligible_frame']]
        frames, order, coverage = select_frames(candidates, declaration['count'], declaration['required_frames'])
        cases[case] = {
            'role': declaration['role'], 'trial': declaration['trial'],
            'source_report': declaration['source_report'],
            'source_report_sha256': REPORTS[declaration['source_report']],
            'canonical_file': record['canonical_file'], 'canonical_sha256': record['canonical_sha256'],
            'ancestor_reports': record['ancestor_reports'], 'source_family_split_assignment': 'unassigned',
            'translation_xy_m': [0.0, 0.0], 'source_fps': 100, 'source_sample_count': 1401,
            'first_eligible_source_frame': declaration['first_eligible_frame'],
            'required_source_frames': declaration['required_frames'],
            'narrow_source_frames': declaration['narrow_frames'], 'source_frames': frames,
            'selected_timestamps_seconds': [record['samples'][frame - 1]['time_seconds'] for frame in frames],
        }
        selection_evidence[case] = {'selection_order': order, 'candidate_pool_count': len(candidates),
                                    'candidate_pool_nearest_selected_rms_m': coverage}
    frozen = {
        'schema': SCHEMA, 'algorithm': 'required_original_frames_then_farthest_root_relative_joint_RMS.v1',
        'algorithm_sha256': sha(Path(__file__).read_bytes()), 'input_sha256': inputs,
        'joint_names': list(names), 'joint_count': 32,
        'metric': 'RMS of32 Euclidean joint displacements after subtracting each sample pelvis; world orientation retained',
        'tie_rule': 'earliest original source frame on an exact numeric tie',
        'source_family_split_assignment': 'unassigned',
        'role_scope': 'Experiment-specific within-source-family learning diagnostic; no independent motion-family split',
        'cases': cases,
        'counts': {'training_world_states': 64, 'reserved_world_states': 32,
                   'training_images_at_five_views': 320, 'reserved_images_at_five_views': 160,
                   'narrow_world_states': 4, 'narrow_images_at_five_views': 20},
    }
    train_cases = [case for case in cases if cases[case]['role'] == 'train']
    selected_train = [records[case]['samples'][frame - 1] for case in train_cases for frame in cases[case]['source_frames']]
    narrow_train = [records[case]['samples'][frame - 1] for case in train_cases for frame in cases[case]['narrow_source_frames']]
    selected_hashes = {row['canonical_person_sha256'] for row in selected_train}
    full_hashes = {row['canonical_person_sha256'] for case in train_cases for row in records[case]['samples']}
    for case, selected in cases.items():
        samples = records[case]['samples']
        neutral = samples[0]['coordinates']
        rows = []
        for frame in selected['source_frames']:
            sample = samples[frame - 1]
            coords = sample['coordinates']
            neutral_distance = pose_distance(coords, neutral)
            rows.append({
                'source_frame': frame, 'time_seconds': sample['time_seconds'],
                'canonical_person_sha256': sample['canonical_person_sha256'],
                'exact_state_in_complete_training_recordings': sample['canonical_person_sha256'] in full_hashes,
                'exact_state_in_selected_training_records': sample['canonical_person_sha256'] in selected_hashes,
                'nearest_broad_training_pose_rms_m': min(pose_distance(coords, row['coordinates']) for row in selected_train),
                'nearest_narrow_training_pose_rms_m': min(pose_distance(coords, row['coordinates']) for row in narrow_train),
                'pose_rms_distance_to_initial_m': neutral_distance,
                'near_neutral_5mm': neutral_distance <= .005,
                'in_declared_recovery_window': frame >= 1301,
            })
        selection_evidence[case]['selected_rows'] = rows
        selection_evidence[case]['all_recording_exact_states_in_complete_training_recordings'] = sum(
            row['canonical_person_sha256'] in full_hashes for row in samples)
    audit = {
        'schema': 'dancemotion.step72.coverage_selection_audit.v1',
        'selection_sha256': sha(encoded(frozen)), 'input_sha256': inputs,
        'status': 'BOUND_CANONICAL_SELECTION_REPRODUCED',
        'quantile_rule': 'empirical nearest rank sorted_values[ceil(p*n)-1]',
        'near_neutral_definition': 'Descriptive only: root-relative RMS joint distance to own initial pose <=0.005meters',
        'cases': selection_evidence,
        'native_steps': 0, 'new_images': 0, 'learner_executed': False,
        'limitations': [
            'All four performances share the fixed-stance source family; roles do not rewrite catalog ancestry or split assignment.',
            'Selection expands existing pose sampling; it introduces no new physical motion, body, camera declaration, or lighting.',
            'Reserved frame301 left also occurs in the cross-phase full recording, but is not a selected training state.',
            'Near-neutral and shared poses remain in primary evaluation; descriptive strata must not silently discard them.',
            'Canonical equality and pose similarity are not RGB duplicate tests; actual new render hashes must be audited.',
            'Changing sampled timestamps also samples different points on the unchanged moving-camera path.',
        ],
    }
    for relative, digest in inputs.items():
        read_bound(project, relative, digest)
    return frozen, audit


def verify_selection(project, frozen):
    """Recompute the frozen plan; return its audit, refusing any changed field."""
    actual, audit = build_selection(project)
    require(actual == frozen, 'Frozen Step72 selection does not reproduce from bound source recordings')
    return audit


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True)
    parser.add_argument('--verify', required=True, help='Existing selection.json to recompute without mutation')
    args = parser.parse_args()
    result = verify_selection(args.project, json.loads(Path(args.verify).read_text()))
    print(result['status'])
