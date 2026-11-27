"""Prepare observer-only inputs at two observation rates and a time-matched gap control."""
import json
from pathlib import Path
here=Path(__file__).resolve().parent
root=here.parent
capture=root/'crossing-scenes/orbit-two/blender-shared'
shots=json.loads((capture/'report.json').read_text())['shots']
obs=root/'crossing-observer'
mapping=json.loads((obs/'images.json').read_text())
raw=json.loads((obs/'rgb-grid-frozen.json').read_text())
poses={mapping[k]:v for k,v in raw['rows'].items()}
for mode,stride,gap in [('dense',1,2),('sparse',10,2),('dense-gap',1,20)]:
    rows=[dict(view=s['view'],tick=s['tick'],time_s=s['time_s'],K=s['K'],extrinsic=s['world_to_camera_cv'],
               poses=poses[str((capture/s['path']).relative_to(root))]) for s in shots if s['tick']%stride==0]
    assert len(rows)==2*(100//stride+1)
    (here/(mode+'-inputs.json')).write_text(json.dumps(rows)+'\n')
    rule=json.loads((root/'temporal-id/protocol.json').read_text())
    rule['max_gap_samples']=gap
    (here/(mode+'-protocol.json')).write_text(json.dumps(rule,indent=2)+'\n')

# Diagnostic upper bound: exact 2D joints. Independently shuffle the two detections
# in every image so list position cannot carry identity between frames.
import numpy as np
rng=np.random.default_rng(7281)
perfect=json.loads((here/'dense-inputs.json').read_text())
names=json.loads((capture/'report.json').read_text())['joints']
for shot in perfect:
    with np.load(capture/(shot['view']+'.npz')) as f:
        xy=f['uv_px'][shot['tick']]
        shot['poses']=[dict(zip(names,p.tolist())) for p in xy[rng.permutation(2)]]
(here/'perfect-inputs.json').write_text(json.dumps(perfect)+'\n')
(here/'perfect-protocol.json').write_bytes((here/'dense-protocol.json').read_bytes())
