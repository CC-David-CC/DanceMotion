"""Validate projection round-trip and compare 2D and fused 3D held-out errors."""
import hashlib
import json
import numpy as np
from train import here,trial,capture,project
from triangulate import reconstruct
manifest=json.loads((here/'training.json').read_text())
pfile=here/'training-test-predictions.npz'
assert manifest['predictions_sha256']==hashlib.sha256(pfile.read_bytes()).hexdigest()
summary={}
with np.load(pfile) as frozen:
    for seed in manifest['test']:
        path=trial(seed)
        with np.load(path/'motion.npz') as m:
            world=m['positions_y_up'][:,[17,19,21]][:,:,[0,2,1]]*[1,-1,1]
        for angle in (0,65,90):
            cal=path/'blender-views/calibration-and-joints.json' if angle==0 else capture(seed,angle)/'cameras.json'
            cameras=json.loads(cal.read_text())['views']
            truth={v:project(world,c) for v,c in cameras.items()}
            assert np.max(np.abs(reconstruct(truth,cameras)-world))<1e-6
            assert all(np.all((p>=0)&(p<320)) for p in truth.values())
            for name in ('known','diverse'):
                pred={v:frozen[f'{name}_{seed}_{angle}_{v}'] for v in truth}
                xyz=reconstruct(pred,cameras)
                p=pred['oblique'];t=truth['oblique']
                wrist=np.linalg.norm(xyz[:,2]-world[:,2],axis=1)*100
                above=t[:,0,1]>t[:,2,1]
                call=p[:,0,1]>p[:,2,1]
                summary[f'{name}_{seed}_{angle}']=dict(frames=len(world),right=int((above==call).sum()),positive=int(above.sum()),
                    above_calls=int(call.sum()),above_correct=int((above&call).sum()),
                    mean_oblique_wrist_px=float(np.linalg.norm(p[:,2]-t[:,2],axis=1).mean()),
                    mean_fused_wrist_cm=float(wrist.mean()),p95_fused_wrist_cm=float(np.percentile(wrist,95)))
(here/'training-scores.json').write_text(json.dumps(summary,indent=2)+'\n')
for angle in (0,65,90):
    for name in ('known','diverse'):
        rows=[summary[f'{name}_{seed}_{angle}'] for seed in manifest['test']]
        print(angle,name,sum(r['right'] for r in rows),sum(r['frames'] for r in rows),
              [round(r['mean_fused_wrist_cm'],1) for r in rows],[round(r['mean_oblique_wrist_px'],1) for r in rows])
