"""Verify the 50 Hz poses and score every MuJoCo step of the fore-aft balance trials."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

root = Path(__file__).resolve().parent
suite = root / 'standing-set'
matrix = suite / 'com-ankle-velocity-fore-aft.json'


def runs(mask, dt):
    changes = np.diff(mask.astype(int), prepend=0, append=0)
    return [[round(start * dt, 6), round(stop * dt, 6)]
            for start, stop in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1), strict=True)]


def audit(row, flags):
    archive = root / row['trajectory']
    folder = archive.parent
    config = json.loads((folder / 'report.json').read_text())
    path = folder / 'step-load-audit.npz'
    source = folder.parent / 'motion.npz'
    assert hashlib.sha256((folder / 'actuated_model.xml').read_bytes()).hexdigest() == row['rig_sha256']
    args = ['--standing-controller', '--standing-target', source, '--size-aware-gains', *flags, '--audit-floor-loads', path]
    for parameter in ('body_scale', 'arm_ratio', 'thigh_ratio', 'torso_ratio', 'capture_hz'):
        args.extend(['--' + parameter.replace('_', '-'), str(config[parameter])])
    args.extend(['--lateral-damping', str(config['lateral_damping_Ns_per_m'])])
    subprocess.run([sys.executable, root / 'track_arms.py', *args], check=True)
    with np.load(path) as step, np.load(archive) as saved:
        assert step['target_sha256'] == row['source_sha256']
        np.testing.assert_array_equal(step['positions_y_up'], saved['positions_y_up'])
        np.testing.assert_array_equal(step['sample_time_s'], saved['time_s'])
        dt = float(step['timestep_s'])
        load = step['floor_normal_N']
        assert dt == config['timestep_s'] and load.shape == (config['steps'], 3) and np.isfinite(load).all()
        unloaded = load.sum(axis=1) <= 0
        nonsole = load[:, 2] > 0
        sole_only = bool(((load[:, :2].sum(axis=1) > 0) & ~nonsole).all())
        return dict(skill=row['skill'], build=row['build'], step_archive=str(path.relative_to(root)),
                    matched_poses=len(saved['time_s']), dt_s=dt, steps=len(load),
                    no_floor_load_intervals_s=runs(unloaded, dt), nonsole_load_intervals_s=runs(nonsole, dt),
                    sampled_sole_only=row['sole_support_all'], step_sole_only=sole_only,
                    step_passed=sole_only and row['realized']['in_place'] and row['realized']['action_pass'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--chest-reference', action='store_true',
                        help='Audit the ten previously passing chest-relative development trials.')
    if parser.parse_args().chest_reference:
        results_file = suite / 'chest-relative-step-support.json'
        comparison = json.loads((suite / 'clearance-bank/arm-reference-results.json').read_text())
        rows = []
        for pair in comparison:
            if pair['group'] == 'development':
                row = pair['chest']
                rows.append(dict(row, trajectory=row['trial'] + '/motion.npz', realized=row['movement'],
                                 sole_support_all=row['sole_only_frames'] == row['frames']))
        flags = ['--arm-gravity', '--reach-aware-ankles', '--reach-aware-lean', '--quadratic-lean-taper']
    else:
        results_file = suite / 'com-fore-aft-step-support.json'
        rows = [r for r in json.loads(matrix.read_text()) if r['fore_aft_balance']]
        flags = ['--world-arm-targets', '--stiffer-arms', '--arm-velocity', '--com-ankles', '--fore-aft-balance']
    with ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(audit, row, flags) for row in rows]
        results = [job.result() for job in jobs]
    results_file.write_text(json.dumps(results, indent=2) + '\n')
