"""Capture both takes in the rotated studio cameras every ten native 50 Hz steps."""
import json
from pathlib import Path
import sys
import numpy as np

here=Path(__file__).resolve().parent
bank=here.parent
sys.path.insert(0,str(bank))
from capture import capture

dest=here/'equal-rate'
ref=bank/'reserved-raises/reserved-2611253102'
shots=json.loads((ref/'capture/scene.json').read_text())['shots']
mapping={}
for name,source in [('original',bank.parent/'raise-right'),('retry',ref)]:
    trajectory=source/'standing-controller-50hz-d450-world-arms2x/motion.npz'
    folder=dest/name
    folder.mkdir(parents=True,exist_ok=True)
    with np.load(trajectory) as data:
        np.testing.assert_allclose(np.diff(data['time_s']),.02)
        ticks=np.arange(0,len(data['time_s']),10)
    capture(folder,trajectory,dict(take=name,source=str(trajectory.relative_to(bank.parent))),camera_shots=shots,source_ticks=ticks)
    saved=json.loads((folder/'capture/scene.json').read_text())['shots']
    for view in ('front','orbit'):
        group=[s for s in saved if s['view']==view]
        np.testing.assert_array_equal([s['source_tick'] for s in group],ticks)
        np.testing.assert_allclose(np.diff([s['time_s'] for s in group]),.2)
        for s in group:
            key=f"{name}-{view}-{s['tick']}.png"
            mapping[key]=dict(clip=name,view=view,tick=s['tick'])
(dest/'images.json').write_text(json.dumps(mapping,indent=2)+'\n')
