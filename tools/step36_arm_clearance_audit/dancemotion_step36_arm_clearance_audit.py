#!/usr/bin/env python3
"""Read-only sampled arm-clearance audit of completed Step 36 recordings.

Run from DanceMotion with python3. No MuJoCo, Blender, installations or simulation.
Reuses the canonical rig and the 95-pair geometric check in src/upper_phrase.py.
Writes ONE new JSON report; never overwrites the experiment or changes its verdict.
This is not a collision-response implementation or a whole-body certificate.
"""
from __future__ import annotations
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
DEPENDENCIES = {
    'foot_states.py': '5c09c6ad0699f3a9fc2a7e84dd95b969c723e6b60d5234870f2c5cdb55363e45',
    'kinematics.py': '79be92e3f0080e7178fafc04d4e8864f99c0117138dbb3ac25090f93466551ec',
    'body_geometry.py': 'e6daed22fdc1c696c3cf8b3c4c7ce9853815d38ed18f7667e34f5a34ba34b8a4',
    'surface_geometry.py': 'bbebd57c0d2096125cf89f333459ab877c63ced130c97490686740c1e96378be',
    'shoe_geometry.py': '7bdb35f0b74764fc93c92417538c129f668827ea810d98977373a7ecf84eb20f',
    'make_releve_sequence.py': '4fe9e39f0dfee1ff8ca2c2e5db443b0c61f871482921b75f165030888c4f327f',
    'scene_contract.py': '64340aad14c1c202198ec0832fb30c40ffbe6d48b302e6eaa4baf9a81bea3bcd',
    'upper_phrase.py': 'b2d41f920e9043f94d309bb109a3453b5ee90c8b0f69c51b04717050f56a47e7',
}
TRIALS = ('powered_no_contact', 'passive_1000hz', 'hold_1000hz',
          'hold_2000hz', 'tilt_forward_1000hz')
GAP_ROUNDOFF_M = 1e-9  # Detection roundoff, NOT allowed physical penetration.


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def strict_json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, 'Duplicate JSON key: ' + key)
            result[key] = value
        return result
    def bad(value):
        raise ValueError('Nonfinite JSON constant: ' + value)
    obj = json.loads(raw, object_pairs_hook=pairs, parse_constant=bad)
    def check(value):
        if isinstance(value, float):
            require(math.isfinite(value), 'Nonfinite JSON number')
        elif isinstance(value, dict):
            for child in value.values():
                check(child)
        elif isinstance(value, list):
            for child in value:
                check(child)
    check(obj)
    return obj


def owned(root, relative):
    part = Path(relative)
    require(not part.is_absolute() and '..' not in part.parts, 'Unsafe project path')
    path = root
    for name in part.parts:
        path = path / name
        require(not path.is_symlink(), 'Refusing symlink: ' + str(path))
    path.resolve().relative_to(root)
    return path


def safe_name(value):
    require(value not in ('', '.', '..') and
            all(c.isascii() and (c.isalnum() or c in '_-.') for c in value), 'Unsafe name')
    return value


def person_positions(rig, person):
    require(isinstance(person, dict) and isinstance(person.get('id'), str), 'Invalid person')
    root = person.get('root_position')
    require(isinstance(root, list) and len(root) == 3 and
            all(type(x) in (float, int) and math.isfinite(x) for x in root), 'Invalid root')
    rotations = person.get('local_rotations')
    require(isinstance(rotations, dict) and set(rotations) <= set(rig.joints), 'Invalid joint set')
    for name, q in rotations.items():
        require(isinstance(q, list) and len(q) == 4 and
                all(type(x) in (float, int) and math.isfinite(x) for x in q), 'Invalid quaternion: ' + name)
        require(abs(math.hypot(*q) - 1.) < 1e-8, 'Nonunit quaternion: ' + name)
    return rig.forward(rotations, root)


def check_trace(rows, trial, rig):
    label = trial['label']
    require(len(rows) == trial['canonical_samples'] and rows, label + ': incomplete trace')
    h = trial['timestep_s']
    require(type(h) in (float, int) and math.isfinite(h) and h > 0, 'Invalid timestep')
    steps = trial['integration_steps']
    require(type(steps) is int and steps >= 0, 'Invalid step count')
    stride = max(1, round(.01 / h))
    indices = list(range(0, steps + 1, stride))
    if indices[-1] != steps:
        indices.append(steps)
    require(len(indices) == len(rows), label + ': invalid canonical sample coverage')
    pid = trial['final_canonical_state']['id']
    for row, step in zip(rows, indices):
        t = row.get('time_seconds')
        require(type(t) in (float, int) and math.isfinite(t) and abs(t - step*h) < 1e-8,
                label + ': invalid trace clock')
        require(row.get('person', {}).get('id') == pid, label + ': identity changed')
        person_positions(rig, row['person'])
    require(abs(rows[-1]['time_seconds'] - trial['duration_s']) < 1e-8, label + ': wrong duration')
    actual_p, actual_q = person_positions(rig, rows[-1]['person'])
    final_p, final_q = person_positions(rig, trial['final_canonical_state'])
    require(max(math.dist(actual_p[k], final_p[k]) for k in actual_p) < 1e-9,
            label + ': final joint positions disagree with report')
    for key, q in actual_q.items():
        expected = final_q[key]
        error = min(math.dist(q, expected), math.dist(q, tuple(-v for v in expected)))
        require(error < 1e-9, label + ': final orientation disagrees with report')


def scan_rows(rows, trial, rig, pairs, distance):
    check_trace(rows, trial, rig)
    worst = None
    first = None
    overlapping_samples = 0
    pair_results = {}
    for row in rows:
        positions, _ = person_positions(rig, row['person'])
        overlapping = False
        for a, b in pairs:
            gap = distance(positions[a.start], positions[a.end],
                           positions[b.start], positions[b.end]) - a.radius - b.radius
            require(math.isfinite(gap), 'Nonfinite capsule gap')
            witness = {'time_s': row['time_seconds'], 'gap_m': gap, 'pair': [a.name, b.name]}
            if worst is None or gap < worst['gap_m']:
                worst = witness
            if gap < -GAP_ROUNDOFF_M:
                overlapping = True
                if first is None:
                    first = witness
                key = (a.name, b.name)
                entry = pair_results.setdefault(key, {'pair': list(key), 'samples': 0,
                    'first_time_s': row['time_seconds'], 'last_time_s': row['time_seconds'],
                    'minimum_gap_m': gap, 'worst_time_s': row['time_seconds']})
                entry['samples'] += 1
                entry['last_time_s'] = row['time_seconds']
                if gap < entry['minimum_gap_m']:
                    entry['minimum_gap_m'] = gap
                    entry['worst_time_s'] = row['time_seconds']
        overlapping_samples += int(overlapping)
    hold = trial.get('posture_hold')
    return {'trial': trial['label'], 'recorded_powered': trial['powered'],
            'recorded_hold_passed': hold['passed'] if hold else None,
            'samples_checked': len(rows), 'pairs_per_sample': len(pairs),
            'sampled_pair_checks': len(rows)*len(pairs),
            'overlapping_samples': overlapping_samples,
            'first_sampled_overlap': first, 'minimum_gap_witness': worst,
            'overlap_pair_summaries': sorted(pair_results.values(), key=lambda x: x['minimum_gap_m']),
            'status': 'SAMPLED_OVERLAP_FOUND' if overlapping_samples else 'NO_OVERLAP_IN_CHECKED_SAMPLES'}


def run(args):
    root = Path(args.project).resolve()
    name, output_name = safe_name(args.run_name), safe_name(args.output_name)
    output = owned(root, 'data/' + output_name + '.json')
    require(not output.exists(), 'Output already exists; use a fresh --output-name')
    snapshots = {}
    def load(relative, expected=None):
        path = owned(root, relative)
        raw = path.read_bytes()
        sha = digest(raw)
        require(expected is None or sha == expected, 'Hash mismatch: ' + relative)
        snapshots[relative] = sha
        return raw
    for filename, sha in DEPENDENCIES.items():
        load('src/' + filename, sha)
    # Reuse the accepted geometry calculation, rather than a second body model.
    sys.path.insert(0, str(root / 'src'))
    from kinematics import make_dancer
    from surface_geometry import body_capsules
    from upper_phrase import arm_clearance_pairs, segment_distance
    rig = make_dancer()
    pairs = arm_clearance_pairs(body_capsules(rig))
    require(len(pairs) == 95, 'Unexpected arm-clearance scope')
    base = 'data/' + name + '/'
    report_raw = load(base + 'report.json')
    report = strict_json(report_raw)
    require(report.get('schema') == 'dancemotion.posture_hold_experiment.v1' and
            report.get('status') == 'POSTURE_HOLD_EXPERIMENT_COMPLETE', 'Need completed Step 36 report')
    trials = report['trials']
    require(len(trials) == len(TRIALS) and {t['label'] for t in trials} == set(TRIALS),
            'Unexpected/missing/duplicate trial')
    require(report['model_file'] == 'actuated_model.xml', 'Unexpected model file')
    load(base + report['model_file'], report['model_sha256'])
    load('data/phrase_step33.json', report['source_sha256'])
    summaries = []
    for label in TRIALS:
        trial = next(t for t in trials if t['label'] == label)
        filename = label + '_canonical.jsonl.gz'
        require(trial['canonical_file'] == filename, 'Unexpected canonical trace filename')
        raw = load(base + filename, trial['canonical_sha256'])
        rows = [strict_json(line) for line in gzip.decompress(raw).splitlines()]
        print('ARM_CLEARANCE_SCAN ' + label, flush=True)
        summary = scan_rows(rows, trial, rig, pairs, segment_distance)
        summaries.append(summary)
        w = summary['minimum_gap_witness']
        print(f"  {summary['status']} samples={len(rows)} min_gap={w['gap_m']*1000:.3f} mm "
              f"t={w['time_s']:.3f}s pair={w['pair']}", flush=True)
    # Do not publish a report against inputs edited during the audit.
    for relative, sha in snapshots.items():
        require(digest(owned(root, relative).read_bytes()) == sha, 'Input changed during audit: ' + relative)
    result = {'schema': 'dancemotion.sampled_arm_clearance_audit.v1',
        'status': 'ARM_CLEARANCE_AUDIT_COMPLETE',
        'experiment_report': base + 'report.json', 'experiment_sha256': digest(report_raw),
        'source_dependency_sha256': DEPENDENCIES,
        'input_sha256': snapshots, 'inputs_unchanged': True,
        'script_sha256': digest(Path(__file__).read_bytes()),
        'simulation_steps_performed': 0, 'detection_roundoff_m': GAP_ROUNDOFF_M,
        'scope': '95 existing capsule pairs: arms against central trunk/head/pelvis and the opposite arm',
        'gap_definition': 'Distance between closed capsule axis segments minus their radii; negative means overlap',
        'trials': summaries,
        'limitations': [
            'Canonical recording samples at 100 Hz plus the final state, not every integration state or continuous time.',
            'No legs, soles, same-arm articulation, or collarbone-attachment collision qualification.',
            'No collision forces or response added. Existing model, traces, and posture verdict remain unchanged.',
            'An arm-clearance pass is not a full-body, anatomical, or physical-validity certificate.',
            'Reported negative gap is a capsule geometric measure, not a full-mesh penetration depth.',
        ]}
    # One create-only output; a failure must never replace an existing audit.
    data = (json.dumps(result, indent=2, allow_nan=False) + '\n').encode()
    with output.open('xb') as stream:
        stream.write(data)
    print('ARM_CLEARANCE_AUDIT_COMPLETE', flush=True)
    print('Report:', output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', default='.')
    parser.add_argument('--run-name', default='mujoco_step36_fixed')
    parser.add_argument('--output-name', default='step36_arm_clearance_audit')
    args = parser.parse_args()
    try:
        run(args)
    except (ValueError, OSError, KeyError, TypeError) as error:
        raise SystemExit('ARM_CLEARANCE_AUDIT_STOP: ' + str(error)) from error


if __name__ == '__main__':
    main()
