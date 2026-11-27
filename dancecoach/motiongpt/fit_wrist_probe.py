"""Static feasibility probe on sampled arm poses; no dynamics or target time warping."""
import json
from pathlib import Path
import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

root = Path(__file__).resolve().parents[2]
model = mj.MjModel.from_xml_path(str(root/'data/mujoco_step66/actuated_model.xml'))
data = mj.MjData(model)
summary = {}
for skill, rel in [('stand','candidates/stand-261125410'),('left','raise-left'),('right','raise-right'),('open','candidates/open-arms-261125411'),('wave','candidates/right-wave-261125420')]:
    folder = root/'dancecoach/motiongpt/standing-set'/rel
    src = np.load(folder/'motion.npz')['positions_y_up']
    sim = np.load(folder/'standing-controller-50hz-d450/motion.npz')
    axis = src[0,2]-src[0,1]
    axis[1]=0
    axis/=np.linalg.norm(axis)
    up=np.array([0.,1.,0.])
    basis=np.stack((axis,np.cross(up,axis),up))
    errors=[]
    for i in range(0,len(sim['time_s']),10):
        frame=sim['time_s'][i]*20
        if frame>len(src)-1:
            continue
        lo=int(frame)
        p=src[lo]+(frame-lo)*(src[min(lo+1,len(src)-1)]-src[lo])
        for side,k in [('left',0),('right',1)]:
            q=sim['targets_qpos'][i]
            sj=model.joint('joint_'+side+'_shoulder')
            ej=model.joint('joint_'+side+'_elbow')
            a=int(sj.qposadr[0]); b=int(ej.qposadr[0])
            ids=[model.body('body_'+side+'_'+name).id for name in ('shoulder','elbow','wrist')]
            target=(p[[18+k,20+k]]-p[16+k])@basis.T
            def residual(v):
                data.qpos[:]=q
                data.qpos[a:a+4]=Rotation.from_rotvec(v[:3]).as_quat(scalar_first=True)
                data.qpos[b]=v[3]
                mj.mj_kinematics(model,data)
                return data.xpos[ids[1:]]-data.xpos[ids[0]]-target
            init=np.r_[Rotation.from_quat(q[a:a+4],scalar_first=True).as_rotvec(),q[b]]
            before=residual(init)
            def objective(v):
                delta=residual(v)
                return np.r_[0.3*delta[0],delta[1],10*max(0,np.linalg.norm(v[:3])-sj.range[1])]
            opt=least_squares(objective,init,bounds=([-np.inf]*3+[ej.range[0]],[np.inf]*3+[ej.range[1]]))
            after=residual(opt.x)
            errors.append([np.linalg.norm(before[1]),np.linalg.norm(after[1]),np.linalg.norm(before[0]),np.linalg.norm(after[0])])
    summary[skill]=dict(zip(['wrist_before','wrist_after','elbow_before','elbow_after'],np.mean(errors,axis=0)))
print(summary)
(root/'dancecoach/motiongpt/standing-set/wrist-fit-probe-m.json').write_text(json.dumps(summary,indent=2)+'\n')
