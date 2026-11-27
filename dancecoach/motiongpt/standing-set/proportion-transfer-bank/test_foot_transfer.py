"""Capture a whole sampled raise on two rig sizes with the FK-based foot fit."""
from pathlib import Path
import json
import sys
import numpy as np

bank=Path(__file__).resolve().parent
sys.path.insert(0,str(bank.parent/'clearance-bank'))
from capture import capture,skin

rows=[]
for scale,arm in ((.9,1.05),(1.1,.95)):
    run=bank.parent/'raise-left'/f'standing-controller-50hz-d450-arm-gravity-body{scale}-arm{arm}-scaled-gains-reach-aware-ankles'
    dest=bank/'foot-fit-transfer'/str(scale)
    dest.mkdir(parents=True,exist_ok=True)
    trajectory=run/'motion.npz'
    report=json.loads((run/'report.json').read_text())
    capture(dest,trajectory,dict(source_sha256=report['target_sha256'],body_scale=scale),
            body_scale=scale,foot_rig=run/'actuated_model.xml')
    archive=dest/'capture'
    with np.load(archive/'mesh.npz') as f:
        poses=f['xyz'][:,0]
        low=f['vertices'][:,0,:,2].min(1)
    old=np.array([skin(p,scale)[:,2].min() for p in poses])
    frames=json.loads((archive/'capture.json').read_text())
    scene=json.loads((archive/'scene.json').read_text())
    assert scene['foot_rig_sha256']==report['rig_sha256']
    assert len(frames)==24 and len(poses)==12
    indices=[s['source_tick'] for s in scene['shots'] if s['view']=='front']
    with np.load(trajectory) as f:
        np.testing.assert_array_equal(poses,f['positions_y_up'][indices][:,:,[0,2,1]]*[1,-1,1])
    rows.append(dict(scale=scale,frames=len(poses),images=len(frames),rig_sha256=report['rig_sha256'],
                     original_min_z_mm=(old*1000).tolist(),fitted_min_z_mm=(low*1000).tolist(),
                     projection_error_px=max(f['max_joint_residual_px'] for f in frames)))
    print(scale,old.min(),low.min(),low.max(),flush=True)
(bank/'foot-fit-transfer/results.json').write_text(json.dumps(rows,indent=2)+'\n')
