"""Export the six consecutive public travel frames around the verified identity switch."""
from pathlib import Path
import json,hashlib
import numpy as np
from PIL import Image
from freeze import here,root,read,torsos
from reference_assignment import TORSO

dest=root.parents[1]/'site/7/held-box'
cap=root/'travel-scenes/travel-two/blender-shared'
hold=here/'hold1s'
def frames(rows):
    return {r['tick']:r for r in rows if r['view']=='front' and r['case']=='travel'}
box=frames(read(here/'boxes.json'))
original=frames(read(here/'predictions.json')['rows'])
recovered=frames(read(hold/'predictions.json')['rows'])
scores=frames(read(hold/'identity-scores.json'))
flow=frames(read(hold/'flow-decisions.json'))
shots=frames([dict(r,case='travel') for r in read(root/'travel/inputs.json')])
report=read(cap/'report.json')
names=[report['joints'].index(k) for k in TORSO]
rows=[]
with np.load(cap/'front.npz') as archive:
    for tick in range(56,62):
        path=cap/'front'/f'{tick:04}.png'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==box[tick]['sha256']
        with Image.open(path) as im:im.convert('RGB').save(dest/f'{tick}.jpg',quality=94)
        if tick>56:assert scores[tick]['donor_tick']==56
        pred=original[tick] if tick==56 else recovered[tick]
        rows.append(dict(tick=tick,time_s=shots[tick]['time_s'],pose=list(torsos(pred)[0].values()),
            matched=scores[57]['donor_torso_id'] if tick==56 else scores[tick]['current_torso_id'],
            flow=None if tick==56 else flow[tick]['flow'],reference=archive['uv_px'][tick][:,names].tolist()))
(dest/'samples.json').write_text(json.dumps(dict(box=box[56]['boxes'][0],samples=rows))+'\n')
