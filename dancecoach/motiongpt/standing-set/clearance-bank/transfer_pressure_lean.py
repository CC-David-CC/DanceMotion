"""Fixed-controller transfer to source-disjoint raises and crossed body/arm builds."""
import concurrent.futures
import hashlib
import itertools
import json
import subprocess
import sys

import numpy as np

from hold_timing import BANK, compare
from raise_labels import contact_events, measure

seen={row['native_positions_sha256'] for row in json.loads((BANK/'inventory.json').read_text())}
targets={}
for side in ('left','right'):
    folder=BANK.parent/'held-out-raises'/f'raise-{side}'
    with np.load(folder/'motion.npz') as source:
        digest=hashlib.sha256(source['positions_y_up'].tobytes()).hexdigest()
    assert digest not in seen
    seen.add(digest)
    targets[side]=(folder,digest)


def run(job):
    side,(size,arm),combined=job
    folder,digest=targets[side]
    resized=size!=1 or arm!=1
    name='standing-controller-50hz-d450-world-arms2x'
    flags=[]
    if combined:
        name+='-arm-velocity'
        flags+=['--arm-velocity','--support-lean']
    if resized:
        name+=f'-body{size}-arm{arm}-scaled-gains'
        flags+=['--body-scale',str(size),'--arm-ratio',str(arm),'--size-aware-gains']
    if combined:
        name+='-support-lean'
    path=folder/name
    if not (path/'report.json').exists() or not (path/'motion.npz').exists():
        path.mkdir(exist_ok=True)
        with (path/'run.log').open('w') as log:
            subprocess.run([sys.executable,BANK.parents[1]/'track_arms.py','--standing-controller',
                            '--standing-skill','raise-'+side,'--standing-target',folder/'motion.npz',
                            '--capture-hz','50','--lateral-damping','450','--world-arm-targets',
                            '--stiffer-arms',*flags],stdout=log,stderr=subprocess.STDOUT,check=True)
    report=json.loads((path/'report.json').read_text())
    assert report['target_sha256']==hashlib.sha256((folder/'motion.npz').read_bytes()).hexdigest()
    with np.load(path/'motion.npz') as data:
        support=contact_events(data)
        realized=measure(data['positions_y_up'],50)
    timing=compare(folder,side,name)
    return dict(side=side,stature=size,arm_ratio=arm,combined=combined,source_positions_sha256=digest,
                rig_sha256=report['rig_sha256'],trajectory=str((path/'motion.npz').relative_to(BANK.parent)),
                **support,measured_raised_sides=realized['sides'],max_toe_excursion_m=report['peak_toe_horizontal_displacement_from_first_sample_m'],
                target_hold_s=timing['target_hold_s'],realized_hold_s=timing['replay_hold_s'],
                hold_disagreement_s=round(timing['target_only_s']+timing['replay_only_s'],3))


jobs=itertools.product(targets,[(.9,1.05),(.9,1.),(1.,1.05),(1.,1.),(1.1,.95)],[False,True])
with concurrent.futures.ThreadPoolExecutor(3) as pool:
    rows=list(pool.map(run,jobs))
for a,b in zip(rows[::2],rows[1::2],strict=True):
    assert a['rig_sha256']==b['rig_sha256'] and a['source_positions_sha256']==b['source_positions_sha256']
(BANK/'pressure-lean-transfer.json').write_text(json.dumps(rows,indent=2)+'\n')
for r in rows:
    print(r['side'],r['stature'],r['combined'],round(100*r['max_toe_excursion_m'],2),r['hold_disagreement_s'],r['first_nonsole_load_above_1_N'],r['measured_raised_sides'])
