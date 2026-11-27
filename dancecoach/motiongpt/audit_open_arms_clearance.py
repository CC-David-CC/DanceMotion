"""Measure the closest point on each collision sole during the zero-load steps."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

root = Path(__file__).resolve().parent
suite = root / 'standing-set'


def inspect(trial):
    folder = (root / trial['step_archive']).parent
    config = json.loads((folder / 'report.json').read_text())
    history = folder / 'step-load-clearance.npz'
    command = [sys.executable, root/'track_arms.py', '--standing-controller', '--standing-target',
               folder.parent/'motion.npz', '--size-aware-gains', '--audit-floor-loads', history]
    if 'fore-aft-arm-velocity' in folder.name:
        command.extend(['--fore-aft-balance','--arm-velocity','--stiffer-arms','--com-ankles','--world-arm-targets'])
    else:
        command.extend(['--arm-gravity','--reach-aware-ankles','--reach-aware-lean','--quadratic-lean-taper'])
    for key in ('body_scale','arm_ratio','thigh_ratio','torso_ratio','capture_hz'):
        command.extend(['--'+key.replace('_','-'),str(config[key])])
    command.extend(['--lateral-damping', str(config['lateral_damping_Ns_per_m'])])
    subprocess.run(command, check=True)
    with np.load(history) as new, np.load(root/trial['step_archive']) as prior:
        for key in prior.files:
            np.testing.assert_array_equal(new[key],prior[key])
        load = new['floor_normal_N']
        clearance = new['sole_floor_distance_m'] * 1000
        dt = float(new['timestep_s'])
        assert np.isfinite(clearance).all() and clearance.shape == (len(load),2)
        intervals = []
        for start,stop in trial['no_floor_load_intervals_s']:
            a,b = round(start/dt),round(stop/dt)
            assert (load[a:b].sum(axis=1)==0).all()
            gap = clearance[a:b]
            intervals.append(dict(start_s=start,end_s=stop,
                                  positive_clearance_both_feet_steps=int((gap.min(axis=1)>0).sum()),
                                  max_closer_sole_clearance_mm=float(gap.min(axis=1).max()),
                                  min_by_foot_mm=gap.min(axis=0).tolist(),max_by_foot_mm=gap.max(axis=0).tolist()))
        return dict(build=trial['build'],damping=config['lateral_damping_Ns_per_m'],
                    history=str(history.relative_to(root)),intervals=intervals)


if __name__=='__main__':
    rows=[]
    for name in ('chest-relative-step-support','chest-relative-d650-step-support','com-fore-aft-step-support'):
        for item in json.loads((suite/(name+'.json')).read_text()):
            row=item.get('step_audit',item)
            if row['skill']=='open-arms':
                rows.append(row)
    with ThreadPoolExecutor(4) as pool:
        result=list(pool.map(inspect,rows))
    (suite/'open-arms-sole-clearance.json').write_text(json.dumps(result,indent=2)+'\n')
