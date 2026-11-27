"""Fit an independent standing generator prefix to the baseline rig's installed shoe geometry."""
import json
from pathlib import Path
import hashlib
import numpy as np
import mujoco as mj
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from omni_alignment import HERE
from pose_admission import standing_reference
from world_reference import BODIES,reference

PARENTS=[-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19]
JOINTS=[0,1,2,4,5,7,8]
LEGS=[0,1,2,4,5,7,8,10,11]


def xyz(rotvec,rest):
    local=Rotation.from_rotvec(rotvec).as_matrix()
    pos=[rest[0]]
    world=[local[0]]
    for j,parent in enumerate(PARENTS[1:],1):
        pos.append(pos[parent]+world[parent]@(rest[j]-rest[parent]))
        world.append(world[parent]@local[j])
    return np.stack(pos)[None,...,[0,2,1]]*[1,1,-1]


def main():
    files=json.loads((HERE/'dart-native-60/physics.json').read_text())
    rigs={}
    for r in files[:3]:
        rig=Path(json.loads((HERE/r['trial']/'report.json').read_text())['rig'])
        m=mj.MjModel.from_xml_path(str(rig/'actuated_model.xml'))
        d=mj.MjData(m)
        standing_reference(m,d,.08)
        target=d.xpos[[m.body('body_'+n).id for n in BODIES]].copy()
        rigs[r['build']]=(m,target)
    with np.load(HERE/'dart-prefix-input.npz') as f:
        pose=f['rotvec'][0].astype(float)
        rest=f['rest'].astype(float)
    def oriented(x):
        new=pose.copy()
        new[JOINTS]=(Rotation.from_rotvec(x.reshape(-1,3))*Rotation.from_rotvec(pose[JOINTS])).as_rotvec()
        return new
    def distances(x,build):
        m,target=rigs[build]
        _,got=reference(m,xyz(oriented(x),rest),30)
        # Toe-midpoint registration fixes the common translation for all joints.
        bias=target[[10,11]].mean(0)-got[0,[10,11]].mean(0)
        return got[0]+bias-target
    def residual(x):
        delta=distances(x,'mri-baseline')[LEGS]
        return np.r_[delta.ravel()*100,x*.1]
    zero=np.zeros(3*len(JOINTS))
    fit=least_squares(residual,zero,bounds=(-.8,.8),max_nfev=500)
    if not fit.success:
        raise RuntimeError(fit.message)
    adjusted=oriented(fit.x)
    path=HERE/'dart-rig-prefix.npz'
    np.savez_compressed(path,rotvec=np.tile(adjusted,(3,1,1)))
    rows={}
    for build in rigs:
        rows[build]={}
        for key,x in [('published',zero),('fitted',fit.x)]:
            d=distances(x,build)
            rows[build][key]=dict(peak_leg_joint_cm=float(100*np.linalg.norm(d[LEGS],axis=1).max()),
                                  peak_foot_cm=float(100*np.linalg.norm(d[[7,8,10,11]],axis=1).max()),
                                  ankle_height_difference_cm=float(100*(d[7,2]-d[8,2])))
    (HERE/'dart-rig-prefix.json').write_text(json.dumps(dict(rows=rows,fitted_to='mri-baseline',
        optimized_joint_ids=JOINTS,rotation_changes_rad=fit.x.reshape(-1,3).tolist(),
        prefix_sha256=hashlib.sha256(path.read_bytes()).hexdigest()),indent=2)+'\n')
    print(rows)


if __name__=='__main__':
    main()
