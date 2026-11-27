"""Compare named group wrist projections directly to their original MotionGPT arrays."""
import json
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
rows = []
for scene in sorted((root/'scenes').glob('*-10')):
    renders = scene/'blender-640'
    capture = json.loads((renders/'report.json').read_text())
    names = capture['joints']
    assert [names.index(k) for k in ('left_wrist','right_wrist')] == [20,21]
    for track,actor in enumerate(capture['tracks']):
        native = np.load(root/actor['source']/'motion.npz')['positions_y_up']
        positioned = native+actor['translation_m']
        world = positioned[:,:,[0,2,1]]*[1,-1,1]
        max_error = 0.
        for view in ('front','side','diagonal','low','orbit'):
            shots = [s for s in capture['shots'] if s['view']==view]
            with np.load(renders/(view+'.npz')) as label:
                for i,s in enumerate(shots):
                    tick = s['tick']
                    assert tick == label['ticks'][i]
                    camera = np.array(s['K'])@np.array(s['world_to_camera_cv'])[:3]
                    points = world[tick,20:22]@camera[:,:3].T+camera[:,3]
                    diff = points[:,:2]/points[:,2:]-label['uv_px'][i,track,20:22]
                    max_error = max(max_error,float(np.linalg.norm(diff,axis=1).max()))
        assert max_error<.001
        forward = (native[:,10:12]-native[:,7:9]).mean(axis=1)
        lateral = np.cross(forward,[0,1,0])
        shoulders = native[:,17]-native[:,16]
        cosine = (lateral*shoulders).sum(axis=1)/(np.linalg.norm(lateral,axis=1)*np.linalg.norm(shoulders,axis=1))
        rows.append(dict(scene=scene.name,track=actor['id'],source=actor['source'],wrist_projections_checked=80,
                         max_error_px=max_error,median_foot_shoulder_alignment=float(np.median(cosine))))
assert len(rows)==20
(root.parents[1]/'site/6/ensemble-views/ensemble-side-audit.json').write_text(json.dumps(rows,indent=2)+'\n')
print(sum(r['wrist_projections_checked'] for r in rows),max(r['max_error_px'] for r in rows))
