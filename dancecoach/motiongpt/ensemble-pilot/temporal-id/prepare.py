import json
from pathlib import Path
here=Path(__file__).resolve().parent
root=here.parent
for rig,scene,folder,run in [('changed','transfer-scenes/physical-six','blender-shared','transfer-observer'),
                              ('earlier','transfer-scenes/physical-six','blender-original','original-observer'),
                              ('sweeps','scenes/ensemble_a-10','blender-shared','pose-evaluation-shared'),
                              ('steps','scenes/ensemble_b-10','blender-shared','pose-evaluation-shared')]:
    report=json.loads((root/scene/folder/'report.json').read_text())
    mapping=json.loads((root/run/'images.json').read_text())
    raw=json.loads((root/run/'rgb-grid-frozen.json').read_text())
    poses={mapping[k]:v for k,v in raw['rows'].items()}
    shots=[dict(view=s['view'],tick=s['tick'],time_s=s['time_s'],K=s['K'],extrinsic=s['world_to_camera_cv'],
                poses=poses[str(Path(scene)/folder/s['path'])]) for s in report['shots']]
    (here/(rig+'-inputs.json')).write_text(json.dumps(shots)+'\n')
