"""Export images only; verify unique sources and frozen shapes before inference."""
import json
from pathlib import Path
import sys
import numpy as np
here=Path(__file__).resolve().parent
base=here.parents[1]
sys.path.insert(0,str(base))
from prepare import gray,source_id
root=base.parents[5]
excluded={r['motion'] for f in (base/'training.json',here.parent/'training.json') for r in json.loads(f.read_text())['sources']}
excluded.update(json.loads((here.parent/'training.json').read_text())['eval_ids'])
for seq in ('left401','right402'):
    folder=base.parent/seq
    cam=json.loads((folder/'cameras.json').read_text())
    source=source_id((root/cam['trial']).parent)
    assert source not in excluded
    excluded.add(source)
    for shirt in ('blue','green'):
        x=np.stack([np.stack([gray(p) for p in sorted((folder/shirt/'rgb'/v).glob('*.png'))]) for v in ('front','oblique')])
        assert x.shape==(2,len(cam['time_s']),160,160)
        np.savez_compressed(base/f'input-{seq}-{shirt}.npz',x=x)
