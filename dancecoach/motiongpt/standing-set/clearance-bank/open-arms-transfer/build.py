"""Render the original open-arms controller trajectory on the reserved test camera rig."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

here = Path(__file__).resolve().parent
bank = here.parent
sys.path.insert(0,str(bank))
from capture import capture

source = bank.parent/'open-arms'
with np.load(source/'motion.npz') as f:
    source_hash = hashlib.sha256(f['positions_y_up'].tobytes()).hexdigest()
trajectory = source/'standing-controller-50hz-d450/motion.npz'
dense = '--5hz' in sys.argv
destination = bank/'open-arms-5hz' if dense else here
folder = destination/'open-arms'
folder.mkdir(parents=True,exist_ok=True)
with np.load(trajectory) as recording:
    ticks = list(range(0,len(recording["time_s"]),10)) if dense else None
capture(folder,trajectory,dict(source_sha256=source_hash,realized_sha256=hashlib.sha256(trajectory.read_bytes()).hexdigest()),source_ticks=ticks)
manifest = {}
for image in sorted((folder/'capture').glob('*/*.png')):
    key = hashlib.sha256(str(image.relative_to(destination)).encode()).hexdigest()+'.png'
    manifest[key] = dict(clip=folder.name,view=image.parent.name,tick=int(image.stem))
assert len(manifest)==(2*len(ticks) if dense else 24)
(destination/'images.json').write_text(json.dumps(manifest))
