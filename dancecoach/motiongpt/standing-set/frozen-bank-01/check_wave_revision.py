"""Regression check of the post-bank lumbar feedback and damping revision."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

bank=Path(__file__).resolve().parent
suite=bank.parent
sys.path.insert(0,str(suite.parent))
from body_size import baseline_equivalent_pose
from run_standing_suite import measure

cases={'stand':'candidates/stand-261125410','raise-left':'raise-left','raise-right':'raise-right',
       'open-arms':'candidates/open-arms-261125650','right-wave':'candidates/right-wave-261125483',
       'bank-wave':'frozen-bank-01/right-wave-261125714'}

def simulate(case):
    label,scale,arms=case
    source=suite/cases[label]
    folder=source/'diagnostics/lumbar-high-damping'
    folder.mkdir(parents=True,exist_ok=True)
    try:
        os.link(source/'motion.npz',folder/'motion.npz')
    except FileExistsError:
        pass
    trial=folder/f'standing-controller-50hz-d700-arm-gravity-body{scale}-arm{arms}-scaled-gains-reach-aware-ankles'
    if not (trial/'report.json').is_file():
        with (folder/f'physics-{scale}.log').open('w') as log:
            subprocess.run([sys.executable,str(suite.parent/'track_arms.py'),'--standing-target',str(folder/'motion.npz'),
                            '--standing-controller','--capture-hz','50','--lateral-damping','700','--arm-gravity',
                            '--support-lean','--size-aware-gains','--reach-aware-ankles','--body-scale',str(scale),
                            '--arm-ratio',str(arms)],check=True,stdout=log,stderr=log)
    z=np.load(trial/'motion.npz')
    loads=z['ground_normal_N_left_right_other']
    metric=measure('right-wave' if label=='bank-wave' else label,baseline_equivalent_pose(z['positions_y_up'],scale,arms))
    support=bool(((loads[:,:2].sum(1)>0)&(loads[:,2]==0)).all())
    return dict(case=label,scale=scale,support=support,action=metric,passed=support and metric['in_place'] and metric['action_pass'])

with ThreadPoolExecutor(5) as pool:
    rows=list(pool.map(simulate,[(name,s,a) for name in cases for s,a in ((.9,1.05),(1.1,.95))]))
(bank/'post-bank-regression.json').write_text(json.dumps(rows,indent=2)+'\n')
