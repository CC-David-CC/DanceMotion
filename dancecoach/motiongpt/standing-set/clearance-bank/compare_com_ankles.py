"""Evaluate a single fore-aft ankle balance rule on two raises and two rigs."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import itertools
import json
import subprocess
import sys

import numpy as np

from hold_timing import BANK, compare
from raise_labels import contact_events, measure


def run(case):
    folder,side,length,radius = case
    flags = ['--arm-ratio',str(length),'--arm-radius-ratio',str(radius)] if (length,radius)!=(1.,1.) else []
    base = 'standing-controller-50hz-d450-world-arms2x'
    if flags:
        base += f'-body1.0-arm{length}'
        if length!=radius:
            base += f'-radius{radius}'
    candidate = base+'-com-ankles'
    out = folder/candidate
    out.mkdir(exist_ok=True)
    if not (out/'report.json').exists() or not (out/'motion.npz').exists():
        with (out/'run.log').open('w') as log:
            subprocess.run([sys.executable,BANK.parents[1]/'track_arms.py','--standing-controller','--standing-skill','raise-'+side,
                        '--standing-target',folder/'motion.npz','--capture-hz','50','--lateral-damping','450',
                        '--world-arm-targets','--stiffer-arms','--com-ankles',*flags],stdout=log,stderr=subprocess.STDOUT,check=True)
    row = dict(source=folder.name,side=side,arm_length_ratio=length,arm_radius_ratio=radius)
    previous = json.loads((folder/base/'report.json').read_text())
    for key,name in [('baseline',base),('com_ankles',candidate)]:
        report=json.loads((folder/name/'report.json').read_text())
        assert all(previous[k]==report[k] for k in ('rig_sha256','target_sha256','steps','mujoco','capture_hz'))
        path=folder/name/'motion.npz'
        with np.load(path) as d:
            contacts=contact_events(d)
            sides=measure(d['positions_y_up'],50)['sides']
        row[key]=dict(**contacts,raised_sides=sides, max_toe_excursion_m=report['peak_toe_horizontal_displacement_from_first_sample_m'],
                      hold=compare(folder,side,name),min_root_m=report['root_height_min_m'],
                      trajectory=str(path.relative_to(BANK.parent)),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return row


cases=[(BANK.parent/'held-out-raises'/f'raise-{side}',side,length,radius)
       for side,length,radius in itertools.product(('left','right'),(1.,1.05),(1.,1.05))]
cases.append((BANK/'clearance-2611252103','left',1.,1.))
with ThreadPoolExecutor(3) as pool:
    rows=list(pool.map(run,cases))
(BANK/'com-ankles-results.json').write_text(json.dumps(rows,indent=2)+'\n')
for r in rows:
    s=r['com_ankles']
    print(r['side'],r['arm_length_ratio'],s['first_nonsole_load_above_1_N'],s['max_toe_excursion_m'],s['raised_sides'])
