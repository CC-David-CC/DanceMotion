import json
from pathlib import Path
here=Path(__file__).resolve().parent
root=here.parent
cap=root/'travel-scenes/travel-two/blender-shared'
obs=root/'travel-observer'
report=json.loads((cap/'report.json').read_text())
raw=json.loads((obs/'rgb-grid-frozen.json').read_text())
mapping=json.loads((obs/'images.json').read_text())
poses={mapping[k]:v for k,v in raw['rows'].items()}
shots=[dict(view=s['view'],tick=s['tick'],time_s=s['time_s'],K=s['K'],extrinsic=s['world_to_camera_cv'],
            poses=poses[str((cap/s['path']).relative_to(root))]) for s in report['shots']]
(here/'inputs.json').write_text(json.dumps(shots)+'\n')
