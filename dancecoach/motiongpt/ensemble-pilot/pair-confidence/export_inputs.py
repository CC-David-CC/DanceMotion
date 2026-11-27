"""Package only camera matrices and frozen image predictions for the two-view observer."""
import json
from pathlib import Path

here=Path(__file__).resolve().parent
root=here.parent
for rig,folder,observer in [('changed','blender-shared','transfer-observer'),('earlier','blender-original','original-observer')]:
    captures=root/'transfer-scenes/physical-six'/folder
    report=json.loads((captures/'report.json').read_text())
    mapping=json.loads((root/observer/'images.json').read_text())
    raw=json.loads((root/observer/'physical-rgb-heatmap-rgb-grid-frozen.json').read_text())
    poses={mapping[k]:v for k,v in raw['rows'].items()}
    shots=[dict(view=s['view'],tick=s['tick'],K=s['K'],extrinsic=s['world_to_camera_cv'],
                poses=poses[str((captures/s['path']).relative_to(root))]) for s in report['shots']]
    assert len(shots)==40
    (here/(rig+'-inputs.json')).write_text(json.dumps(shots)+'\n')
