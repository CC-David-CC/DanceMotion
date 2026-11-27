"""Use hand/body collision geometry to move an arm guide away from the torso and thighs."""
import mujoco as mj
import numpy as np
from scipy.ndimage import maximum_filter1d,gaussian_filter1d
from scipy.spatial.transform import Rotation


def separate(model,keys,margin=.025):
    d=mj.MjData(model)
    names=[model.geom(i).name for i in range(model.ngeom)]
    stats={}
    for side,sign in [('left',-1),('right',1)]:
        shoulder=model.body(f'body_{side}_shoulder').id
        wrist=model.body(f'body_{side}_wrist').id
        joint=model.joint(f'joint_{side}_shoulder')
        adr=int(joint.qposadr[0])
        hand={i for i,n in enumerate(names) if n.startswith('surface_'+side+'_') and ('palm' in n or 'elbow_to' in n)}
        surfaces={i for i,n in enumerate(names) if n.startswith('surface_') and
                  any(word in n for word in ('hip','knee','pelvis','chest','thoracic','lumbar','head_volume'))}
        pairs=[(a,b) for a,b in zip(model.pair_geom1,model.pair_geom2,strict=True)
               if (a in hand and b in surfaces) or (b in hand and a in surfaces)]
        def distance():
            return min(mj.mj_geomDistance(model,d,a,b,.05,None) for a,b in pairs)
        axes=[]
        angles=[]
        before=[]
        base=keys[:,adr:adr+4].copy()
        for i,pose in enumerate(keys):
            d.qpos[:]=pose
            mj.mj_kinematics(model,d)
            before.append(distance())
            ray=d.xpos[wrist]-d.xpos[shoulder]
            axis=np.cross(ray,[sign,0,0])
            axis/=max(1e-12,np.linalg.norm(axis))
            axis=d.xmat[shoulder].reshape(3,3).T@axis
            axes.append(axis)
            angle=0.
            original=Rotation.from_quat(base[i],scalar_first=True)
            while distance()<margin and angle<np.deg2rad(45):
                angle+=np.deg2rad(1.)
                d.qpos[adr:adr+4]=(original*Rotation.from_rotvec(axis*angle)).as_quat(scalar_first=True)
                mj.mj_kinematics(model,d)
            angles.append(angle)
        angle=gaussian_filter1d(maximum_filter1d(angles,7,mode='nearest'),1.,mode='nearest')
        result=Rotation.from_quat(base,scalar_first=True)*Rotation.from_rotvec(angle[:,None]*axes)
        keys[:,adr:adr+4]=result.as_quat(scalar_first=True)
        after=[]
        for pose in keys:
            d.qpos[:]=pose
            mj.mj_kinematics(model,d)
            after.append(distance())
        stats[side]=dict(minimum_before_m=min(before),minimum_after_m=min(after),
                         maximum_adjustment_deg=float(np.degrees(angle.max())),pairs=len(pairs),
                         shoulder_peak_deg=float(np.degrees(result.magnitude().max())))
    return stats
