"""Score the paired velocity feed-forward runs against all five distinct targets."""
import argparse
import json
import hashlib
import numpy as np

from hold_timing import BANK, SIDES, compare

base = 'standing-controller-50hz-d450-world-arms2x'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--with-fore-aft', action='store_true', help='Also score fore–aft balance with and without velocity feed-forward.')
args = parser.parse_args()
branches = [('baseline', base), ('velocity', base+'-arm-velocity')]
output = 'hold-velocity-results.json'
if args.with_fore_aft:
    branches.extend([('fore_aft', base+'-fore-aft'), ('combined', base+'-fore-aft-arm-velocity')])
    output = 'hold-balance-results.json'
rows = []
for run in json.loads((BANK/'inventory.json').read_text()):
    if run['duplicate_of']:
        continue
    folder = BANK / f"clearance-{run['seed']}"
    row = {k: run[k] for k in ('seed', 'side', 'split', 'native_positions_sha256')}
    reference = json.loads((folder/base/'report.json').read_text())
    for mode, controller in branches:
        report = json.loads((folder/controller/'report.json').read_text())
        assert all(report[k] == reference[k] for k in ('rig_sha256','target_sha256','mujoco','steps','timestep_s','capture_hz'))
        path = folder/controller/'motion.npz'
        with np.load(path) as data:
            force = data['ground_normal_N_left_right_other']
            assert np.isfinite(force).all()
            scores = {side:compare(folder,side,controller) for side in SIDES}
            row[mode] = dict(scores=scores, min_foot_load_N=float(force[:,:2].sum(1).min()),
                             max_other_load_N=float(force[:,2].max()), root_min_m=report['root_height_min_m'],
                             max_toe_drift_m=report['peak_toe_horizontal_displacement_from_first_sample_m'],
                             trajectory_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    rows.append(row)
(BANK/output).write_text(json.dumps(rows,indent=2)+'\n')
