"""Choose wrist rotations in the hand's unobserved rotational degrees of freedom."""
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation


def plan(model, keys, margin=.004):
    data=mj.MjData(model)
    probes=np.empty(6)
    jac=np.empty((2,3,model.nv))
    before=keys.copy()
    names=[model.geom(g).name for g in range(model.ngeom)]
    for side in ('left','right'):
        wrist=model.joint(f'joint_{side}_wrist')
        pos=int(wrist.qposadr[0])
        dof=int(wrist.dofadr[0])
        hand={g for g,name in enumerate(names) if name.startswith('surface_'+side+'_') and 'palm' in name}
        pairs=[(a,b) for a,b in zip(model.pair_geom1,model.pair_geom2,strict=True) if (a in hand) != (b in hand)]
        for k in range(1,len(keys)):
            data.qpos[:]=keys[k]
            data.qpos[pos:pos+4]=keys[k-1,pos:pos+4]
            neutral=Rotation.from_quat(before[k,pos:pos+4],scalar_first=True)
            for iteration in range(12):
                mj.mj_kinematics(model,data)
                mj.mj_comPos(model,data)
                rows=[]
                distances=[]
                for a,b in pairs:
                    distance=mj.mj_geomDistance(model,data,a,b,margin+.001,probes)
                    if distance>=margin or abs(distance)<1e-10:
                        continue
                    for n,g in enumerate((a,b)):
                        mj.mj_jac(model,data,jac[n],None,probes[3*n:3*n+3],model.geom_bodyid[g])
                    direction=(probes[3:]-probes[:3])/distance
                    derivative=direction@(jac[1]-jac[0])[:,dof:dof+3]
                    if np.linalg.norm(derivative)>1e-5:
                        rows.append(derivative)
                        distances.append(margin-distance)
                current=Rotation.from_quat(data.qpos[pos:pos+4],scalar_first=True)
                home=(current.inv()*neutral).as_rotvec()
                # Relax gradually toward neutral when the fingers have space.
                if not rows:
                    if iteration==0:
                        data.qpos[pos:pos+4]=(current*Rotation.from_rotvec(.06*home)).as_quat(scalar_first=True)
                    break
                J=np.asarray(rows)
                delta=np.linalg.solve(J.T@J+.00002*np.eye(3),J.T@distances+.00002*home)
                change=delta*min(1.,.07/max(1e-9,np.linalg.norm(delta)))
                rot=(current*Rotation.from_rotvec(change)).as_rotvec()
                max_angle=wrist.range[1]-.02
                rot*=min(1.,max_angle/max(1e-9,np.linalg.norm(rot)))
                data.qpos[pos:pos+4]=Rotation.from_rotvec(rot).as_quat(scalar_first=True)
                if np.linalg.norm(change)<1e-5:
                    break
            keys[k,pos:pos+4]=data.qpos[pos:pos+4]
    return keys
