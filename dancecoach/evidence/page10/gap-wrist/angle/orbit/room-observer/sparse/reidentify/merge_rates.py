"""Use either visible track per view; abstain if both visible tracks disagree by over two pixels."""
from pathlib import Path
import json
import numpy as np

here=Path(__file__).resolve().parent
(here/'merged').mkdir(exist_ok=True)
for take in json.loads((here/'protocol.json').read_text())['clips']:
    filename=f'{take}-tracks.json'
    base=json.loads((here/filename).read_text())
    dense=json.loads((here/'25hz'/filename).read_text())
    for name,view in base['views'].items():
        other=dense['views'][name]
        for i,t in enumerate(view['ticks']):
            j=other['ticks'].index(t)
            assert view['image_sha256'][i]==other['image_sha256'][j]
            pts=[np.array(v['pixels'][n]) for v,n in [(view,i),(other,j)] if v['visible'][n]]
            view['visible'][i]=bool(pts and (len(pts)==1 or np.linalg.norm(pts[0]-pts[1])<=2))
            if view['visible'][i]:view['pixels'][i]=np.mean(pts,axis=0).tolist()
    (here/'merged'/filename).write_text(json.dumps(base,indent=1)+'\n')
