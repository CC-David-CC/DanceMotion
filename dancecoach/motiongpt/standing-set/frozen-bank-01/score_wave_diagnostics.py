"""Compare post-evaluation variants on the failed wave, separately from frozen scores."""
import json
from pathlib import Path
import sys
import numpy as np

bank = Path(__file__).resolve().parent
sys.path.insert(0,str(bank.parents[1]))
from body_size import baseline_equivalent_pose
from run_standing_suite import measure

source = bank/'right-wave-261125714'
rows = []
for path in sorted(source.rglob('standing-controller*/report.json')):
    config = json.loads(path.read_text())
    with np.load(path.with_name('motion.npz')) as z:
        t = z['time_s']
        loads = z['ground_normal_N_left_right_other']
        pose = z['positions_y_up']
        action = measure('right-wave',baseline_equivalent_pose(pose,config['body_scale'],config['arm_ratio']))
    def first(mask):
        return float(t[mask][0]) if mask.any() else None
    other = first(loads[:,2]>0)
    unsupported = first(loads[:,:2].sum(1)<=0)
    support_ok = other is None and unsupported is None
    row = dict(trial=str(path.parent.relative_to(source)),scale=config['body_scale'],frames=len(t),first_nonsole_ground_load_s=other,
               first_without_sole_load_s=unsupported,min_pelvis_height_m=config['root_height_min_m'],
               final_pelvis_height_m=config['root_height_final_m'],peak_toe_travel_m=config['peak_toe_horizontal_displacement_from_first_sample_m'],
               mean_right_wrist_error_m=config['reach']['mean_wrist_error_m'][1],action=action,
               passed=bool(support_ok and action['action_pass'] and action['in_place']))
    rows.append(row)
(source/'post-evaluation-diagnostics.json').write_text(json.dumps(rows,indent=2)+'\n')
for row in rows:
    print(row['trial'],row['passed'],row['action']['in_place'],round(row['min_pelvis_height_m'],2),round(row['mean_right_wrist_error_m'],2))
