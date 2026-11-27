from pathlib import Path
import json
import numpy as np
here=Path(__file__).resolve().parent
out=[]
for case in ('travel','orbit'):
    shots=json.loads((here/case/'scene.json').read_text())['shots']
    cams={(s['view'],s['tick']):(np.array(s['K'])@np.array(s['world_to_camera_cv'])[:3]).tolist() for s in shots}
    out.extend(dict(case=case,tick=t,cameras=[cams[v,t] for v in ('front','orbit')]) for t in range(101))
(here/'calibration.json').write_text(json.dumps(out))
