"""Apply the predeclared source and contact gates to prompted weight shifts."""
import json
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
rows = []
for folder in sorted(root.glob('shift-*')):
    side = folder.name.split('-')[1]
    sign = 1 if side=='right' else -1
    pose = np.load(folder/'motion.npz')['positions_y_up']
    axis = pose[0,2] - pose[0,1]
    axis[1] = 0
    axis /= np.linalg.norm(axis)
    offset = (pose[:,0] - pose[:,[7,8]].mean(1)) @ axis
    offset = sign*(offset-offset[0])
    ankle_displacement = (pose[:,7:9]-pose[0,7:9])[:,:,[0,2]]
    travel = np.linalg.norm(ankle_displacement,axis=2).max()
    row = dict(clip=folder.name, source_peak_toward_requested_m=float(offset.max()),
               final_offset_m=float(offset[-1]),max_ankle_travel_m=float(travel),
               source_pass=bool(offset.max()>=.035 and abs(offset[-1])<=.025 and travel<=.05))
    trial = folder/'standing-controller-50hz-d450-arm-gravity-weight-shift'
    if (trial/'motion.npz').is_file():
        motion = np.load(trial/'motion.npz')
        loads = motion['ground_normal_N_left_right_other']
        share = loads[:,int(side=='right')]/np.maximum(loads[:,:2].sum(1),1e-9)
        runs = np.split(np.where(share>=.65)[0], np.flatnonzero(np.diff(np.where(share>=.65)[0])!=1)+1)
        hold = max(max(0,len(r)-1)/50 for r in runs)
        support = ((loads[:,:2]>0).all(1) & (loads[:,2]==0)).all()
        tail = share[-25:].mean()
        row.update(peak_sole_load_share=float(share.max()),continuous_hold_s=hold,last_half_second_mean_share=float(tail),
                   bilateral_sole_support=bool(support),physics_pass=bool(support and hold>=.5 and .4<=tail<=.6))
    rows.append(row)
(root/'scores.json').write_text(json.dumps(rows,indent=2)+'\n')
print(json.dumps(rows,indent=2))
