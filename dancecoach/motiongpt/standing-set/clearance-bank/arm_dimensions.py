"""Cross arm segment length and radius at nominal stature on the two transfer raises."""
import argparse
import concurrent.futures
import hashlib
import itertools
import json
import subprocess
import sys

import mujoco
import numpy as np

from hold_timing import BANK
from raise_labels import contact_events, measure


def run(case):
    side,length,radius,combined,scaled = case
    folder = BANK.parent/'held-out-raises'/f'raise-{side}'
    base = 'standing-controller-50hz-d450-world-arms2x'
    name = base + ('-arm-velocity' if combined else '')
    flags = ['--arm-velocity','--support-lean'] if combined else []
    if length!=1 or radius!=1:
        flags += ['--arm-ratio',str(length),'--arm-radius-ratio',str(radius)]
        name += f'-body1.0-arm{length}'
        if radius!=length:
            name += f'-radius{radius}'
        if scaled:
            flags.append('--size-aware-gains')
            name += '-scaled-gains'
    if combined:
        name += '-support-lean'
    out = folder/name
    if not (out/'report.json').exists() or not (out/'motion.npz').exists():
        out.mkdir(exist_ok=True)
        with (out/'run.log').open('w') as log:
            subprocess.run([sys.executable,BANK.parents[1]/'track_arms.py','--standing-controller',
                            '--standing-skill',f'raise-{side}','--standing-target',folder/'motion.npz',
                            '--world-arm-targets','--stiffer-arms','--capture-hz','50',
                            '--lateral-damping','450',*flags],stdout=log,stderr=subprocess.STDOUT,check=True)
    xml = out/'actuated_model.xml' if length!=1 or radius!=1 else BANK.parents[3]/'data/mujoco_step66/actuated_model.xml'
    model = mujoco.MjModel.from_xml_path(str(xml))
    reach = sum(np.linalg.norm(model.body(f'body_left_{joint}').pos) for joint in ('elbow','wrist'))
    thickness = float(model.geom('surface_left_shoulder_to_left_elbow').size[0])
    report = json.loads((out/'report.json').read_text())
    assert np.isclose(reach, (.25**2+.24**2)**.5*length + np.sqrt(2)*.19*length)
    assert np.isclose(thickness,.045*radius)
    with np.load(out/'motion.npz') as data:
        contacts = contact_events(data)
        raised = measure(data['positions_y_up'],50)['sides']
    return dict(size_adjusted_gains=bool(scaled and (length!=1 or radius!=1)),side=side,length_ratio=length,radius_ratio=radius,combined=combined,
                reach_m=float(reach),upper_arm_radius_m=thickness,mass_kg=float(model.body_mass.sum()),
                compiled_from_xml_sha256=hashlib.sha256(xml.read_bytes()).hexdigest(),raised_sides=raised,
                **contacts,max_toe_excursion_m=report['peak_toe_horizontal_displacement_from_first_sample_m'],
                trajectory=str((out/'motion.npz').relative_to(BANK.parent)))


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--compare-gains',action='store_true')
args = parser.parse_args()
cases = itertools.product(('left','right'),(1.,1.05),(1.,1.05),(False,True))
jobs = [(*case,scaled) for case in cases for scaled in
        ((False,True) if args.compare_gains and case[1:3]!=(1.,1.) else (True,))]
with concurrent.futures.ThreadPoolExecutor(3) as pool:
    rows=list(pool.map(run,jobs))
name = 'arm-dimension-gains.json' if args.compare_gains else 'arm-dimensions.json'
(BANK/name).write_text(json.dumps(rows,indent=2)+'\n')
