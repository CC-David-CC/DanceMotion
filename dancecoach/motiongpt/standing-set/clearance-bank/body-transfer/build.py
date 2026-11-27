"""Cross uniform stature and arm proportions at a fixed test motion, timing and camera rig."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys
import numpy as np
here=Path(__file__).resolve().parent
bank=here.parent
sys.path.insert(0,str(bank))
from capture import capture
motion=bank.parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--retry', action='store_true', help='Capture the reserved left raise on the same four rigs.')
retry = parser.parse_args().retry
source=bank/('reserved-raises/reserved-2611253101/motion.npz' if retry else 'clearance-2611252107/motion.npz')
if retry:
    here=bank/'body-transfer-retry'
    here.mkdir(exist_ok=True)
protocol=json.loads((source.parent/'generation.json').read_text())
with np.load(source) as native:
    digest=hashlib.sha256(native['positions_y_up'].tobytes()).hexdigest()
with np.load(bank/'vitpose-fusion.npz') as model:
    assert digest not in model['source_hashes']
mapping={}
for size,arm in [(.9,1.),(.9,1.05),(1.1,1.),(1.1,.95)]:
    folder=here/f'body-{size}-arm-{arm}'
    folder.mkdir(exist_ok=True)
    local=folder/'motion.npz'
    if not local.exists():
        os.link(source,local)
    args=['--standing-skill','raise-left','--standing-controller','--standing-target',str(local),
          '--capture-hz','50','--lateral-damping','450','--world-arm-targets','--stiffer-arms',
          '--body-scale',str(size),'--arm-ratio',str(arm),'--size-aware-gains']
    sim=folder/f'standing-controller-50hz-d450-world-arms2x-body{size}-arm{arm}-scaled-gains'
    if not (sim/'report.json').exists():
        subprocess.run([sys.executable,motion/'track_arms.py',*args],check=True)
    trajectory=sim/'motion.npz'
    meta=dict(stature=size,arm_ratio=arm,prompt=protocol['prompt'],source_sha256=digest,
              realized_sha256=hashlib.sha256(trajectory.read_bytes()).hexdigest())
    capture(folder,trajectory,meta,size)
    for path in sorted((folder/'capture').glob('*/*.png')):
        key=hashlib.sha256(str(path.relative_to(here)).encode()).hexdigest()+'.png'
        mapping[key]=dict(clip=folder.name,view=path.parent.name,tick=int(path.stem))
assert len(mapping)==96
(here/'images.json').write_text(json.dumps(mapping))
