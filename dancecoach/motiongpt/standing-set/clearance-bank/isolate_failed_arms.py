"""Replay the failed standing target with each arm's source directions held fixed."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from raise_labels import BANK, contact_events

folder = BANK / 'clearance-2611252103'
controller = 'standing-controller-50hz-d450-world-arms2x'
source = folder/'motion.npz'
with np.load(source) as arrays:
    native = arrays['positions_y_up']
arms = dict(left=[16,18,20], right=[17,19,21])
trials = {'both': folder, 'neither': folder/'first-pose-control'}
for moving, frozen in [('left','right'), ('right','left')]:
    trial = folder/f'{moving}-arm-only'
    trial.mkdir(exist_ok=True)
    joints = native.copy()
    # Freeze the whole source chain, preserving the shoulder-relative directions
    # and bend angle the standing controller reads for the stationary arm.
    joints[:,arms[frozen]] = native[0,arms[frozen]]
    assert np.array_equal(joints[:,arms[moving]], native[:,arms[moving]])
    assert np.array_equal(joints[0],native[0])
    np.savez_compressed(trial/'motion.npz',positions_y_up=joints)
    command = [sys.executable, BANK.parents[1]/'track_arms.py','--standing-controller',
               '--standing-skill','raise-left','--standing-target',trial/'motion.npz',
               '--capture-hz','50','--lateral-damping','450','--world-arm-targets','--stiffer-arms']
    with (trial/'simulation.log').open('w') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    trials[moving] = trial

result = {}
report0 = json.loads((folder/controller/'report.json').read_text())
for moving, trial in trials.items():
    report = json.loads((trial/controller/'report.json').read_text())
    assert all(report[k]==report0[k] for k in ('rig_sha256','mujoco','timestep_s','capture_hz','steps'))
    path = trial/controller/'motion.npz'
    with np.load(path) as data:
        feet = data['ground_normal_N_left_right_other']
        assert np.isfinite(feet).all() and len(feet)==190
        result[moving] = dict(**contact_events(data),minimum_total_foot_load_N=float(feet[:,:2].sum(1).min()),
                              minimum_root_height_m=report['root_height_min_m'],
                              max_toe_excursion_m=report['peak_toe_horizontal_displacement_from_first_sample_m'],
                              target_sha256=report['target_sha256'],
                              trajectory_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
(folder/'arm-isolation.json').write_text(json.dumps(result,indent=2)+'\n')
