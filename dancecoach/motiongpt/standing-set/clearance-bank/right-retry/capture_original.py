"""Render the original right raise using the two camera layouts saved for the retry."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

here=Path(__file__).resolve().parent
bank=here.parent
sys.path.insert(0,str(bank))
from capture import capture

source=bank.parent/'raise-right'
trajectory=source/'standing-controller-50hz-d450-world-arms2x/motion.npz'
mapping={}
for layout,other in [('original',bank/'reserved-raises/original-rig'),('rotated',bank/'reserved-raises')]:
    dest=here/layout
    dest.mkdir(exist_ok=True)
    ref=json.loads((other/'reserved-2611253102/capture/scene.json').read_text())
    capture(dest,trajectory,dict(sha256=hashlib.sha256(trajectory.read_bytes()).hexdigest()),camera_shots=ref['shots'])
    for shot in json.loads((dest/'capture/scene.json').read_text())['shots']:
        assert all(shot[k]==ref['shots'][i][k] for i in range(len(ref['shots']))
                   if ref['shots'][i]['view']==shot['view'] for k in ('K','world_to_camera_cv'))
        key=f"{layout}-{shot['view']}-{shot['tick']}.png"
        mapping[key]=dict(clip=layout,view=shot['view'],tick=shot['tick'])
assert len(mapping)==48
(here/'images.json').write_text(json.dumps(mapping,indent=2)+'\n')
