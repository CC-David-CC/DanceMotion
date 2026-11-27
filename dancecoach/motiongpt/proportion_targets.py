"""Preserve source arm directions while matching the rig segment lengths."""
from pathlib import Path
import json
import numpy as np
import mujoco

root = Path(__file__).resolve().parents[2]
model = mujoco.MjModel.from_xml_path(str(root/'data/mujoco_step66/actuated_model.xml'))
data = mujoco.MjData(model)
mujoco.mj_kinematics(model,data)
lengths = np.array([[np.linalg.norm(data.body(f'body_{side}_{b}').xpos-data.body(f'body_{side}_{a}').xpos)
                     for side in ('left','right')] for a,b in [('shoulder','elbow'),('elbow','wrist')]])
report = {}
for rel in ['candidates/stand-261125410','raise-left','raise-right','candidates/open-arms-261125411','candidates/right-wave-261125420']:
    directory = root/'dancecoach/motiongpt/standing-set'/rel
    p = np.load(directory/'motion.npz')['positions_y_up']
    axis = p[0,2]-p[0,1]
    axis[1]=0
    axis/=np.linalg.norm(axis)
    up=np.array([0,1,0])
    basis=np.stack([axis,up,-np.cross(up,axis)])
    ts=np.arange(len(p))/20
    results={}
    for suffix in ['','-fit-path']:
        trial=directory/('standing-controller-50hz-d450'+suffix)
        a=np.load(trial/'motion.npz')
        valid=a['time_s']<=ts[-1]
        t=a['time_s'][valid]
        src=np.stack([np.interp(t,ts,c) for c in p.reshape(len(p),-1).T],axis=1).reshape(-1,22,3)@basis.T
        segments=np.stack([src[:,18:20]-src[:,16:18],src[:,20:22]-src[:,18:20]],axis=1)
        adjusted=segments/np.linalg.norm(segments,axis=-1,keepdims=True)*lengths[None,:,:,None]
        np.testing.assert_allclose(np.linalg.norm(adjusted,axis=-1),np.broadcast_to(lengths,adjusted.shape[:-1]))
        actual=a['positions_y_up'][valid]
        measured=np.stack([actual[:,18:20],actual[:,20:22]],axis=1)-actual[:,None,16:18]
        original=segments.cumsum(axis=1)
        target=adjusted.cumsum(axis=1)
        results[suffix or 'baseline']={label:np.round(100*np.linalg.norm(measured-ref,axis=-1).mean(axis=(0,2)),3).tolist()
                                       for label,ref in [('original_cm',original),('rig_proportioned_cm',target)]}
        np.savez_compressed(trial/'arm-reference-paths.npz',time_s=t,source_relative_y_up_m=original,
                            rig_relative_y_up_m=target,realized_relative_y_up_m=measured)
    report[rel]=results
print(report)
(root/'dancecoach/motiongpt/standing-set/proportion-target-results.json').write_text(json.dumps(report,indent=2)+'\n')
