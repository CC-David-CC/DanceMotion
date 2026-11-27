"""Export synchronized frontal projections and bilateral wrist-height residuals."""
import json
from pathlib import Path
import mujoco
import numpy as np

root=Path(__file__).resolve().parents[2]
model=mujoco.MjModel.from_xml_path(str(root/'data/mujoco_step66/actuated_model.xml'))
data=mujoco.MjData(model)
names='pelvis left_hip right_hip lumbar left_knee right_knee thoracic left_ankle right_ankle chest left_toe right_toe neck left_shoulder right_shoulder head left_shoulder right_shoulder left_elbow right_elbow left_wrist right_wrist'.split()
ids=[model.body('body_'+name).id for name in names]
rows={}
for skill,rel in [('Stand','candidates/stand-261125410'),('Left raise','raise-left'),('Right raise','raise-right'),('Open arms','candidates/open-arms-261125411'),('Wave','candidates/right-wave-261125420')]:
    folder=root/'dancecoach/motiongpt/standing-set'/rel
    source=np.load(folder/'motion.npz')['positions_y_up']
    sim=np.load(folder/'standing-controller-50hz-d450/motion.npz')
    ts=np.arange(len(source))/20
    t=sim['time_s']
    valid=t<=ts[-1]
    t=t[valid]
    source=np.stack([np.interp(t,ts,col) for col in source.reshape(len(source),-1).T],axis=1).reshape(-1,22,3)
    axis=source[0,2]-source[0,1]
    axis[1]=0
    axis/=np.linalg.norm(axis)
    target=np.stack((source@axis,source[:,:,1]),axis=-1)
    fitted=[]
    for q in sim['targets_qpos'][valid]:
        data.qpos[:]=q
        mujoco.mj_kinematics(model,data)
        fitted.append(data.xpos[ids][:,[0,2]].copy())
    poses=[target,np.array(fitted),sim['positions_y_up'][valid][:,:,:2]]
    heights=[p[:,[20,21],1]-p[:,[16,17],1] for p in poses]
    residuals=np.stack([heights[1]-heights[0],heights[2]-heights[1]],axis=1)
    for pose in poses:
        pose[:,:,0]-=pose[0,0,0].copy()
    rows[skill]=dict(time_s=t.round(3).tolist(),poses=np.stack(poses,axis=1).round(4).tolist(),errors_cm=(100*residuals).round(2).tolist())
(root/'dancecoach/site/6/tracking/trials.json').write_text(json.dumps(rows,separators=(',',':')))
