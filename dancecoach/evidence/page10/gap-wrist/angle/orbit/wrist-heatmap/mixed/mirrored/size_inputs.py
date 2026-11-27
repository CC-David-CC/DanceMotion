"""Prepare blind RGB inputs and verify the intended training/evaluation source relationships."""
import json
from pathlib import Path
import sys
import numpy as np
here=Path(__file__).resolve().parent
base=here.parents[1]
sys.path.insert(0,str(base))
from prepare import gray,source_id,trial
train_ids={row['motion'] for p in [base/'training.json',base/'mixed/training.json'] for row in json.loads(p.read_text())['sources']}
root=base.parents[5]
for key in ('441small','451small','451large','left911small'):
    folder=base.parent/key
    cam=json.loads((folder/'cameras.json').read_text())
    parent=(root/cam['trial']).parent
    source=source_id(parent)
    assert source not in train_ids
    assert (source==source_id(trial(451).parent))==key.startswith('451')
    if key=='441small':assert source==source_id(trial(420).parent)
    if key.startswith('left911'):
        seen=json.loads((base/'mixed/training.json').read_text())['eval_ids']
        seen += [source_id(root/f'motiongpt/standing-set/held-out-raises/raise-{side}') for side in ('left','right')]
        assert source not in seen
    for color in ('blue','green'):
        images=np.stack([np.stack([gray(p) for p in sorted((folder/color/'rgb'/view).glob('*.png'))])
                         for view in ('front','oblique')])
        assert images.shape==(2,len(cam['time_s']),160,160)
        np.savez_compressed(base/f'input-{key}-{color}.npz',x=images)
