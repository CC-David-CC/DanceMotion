"""Pose the existing Cesium Man mesh on the 22-joint simulated skeleton."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
root=Path(__file__).resolve().parents[1]
asset = np.load(root/'fixtures/cesium-man/skin.npz')
joints = {'Skeleton_torso_joint_1':0,'Skeleton_torso_joint_2':3,'torso_joint_3':9,
          'Skeleton_neck_joint_1':12,'Skeleton_neck_joint_2':15}
chains = [['Skeleton_torso_joint_1','Skeleton_torso_joint_2','torso_joint_3','Skeleton_neck_joint_1','Skeleton_neck_joint_2']]
for side,offset in [('L',0),('R',1)]:
    leg = [f'leg_joint_{side}_{i}' for i in (1,2,3,5)]
    arm = ['Skeleton_arm_joint_'+s for s in (('L__4_','L__3_','L__2_') if side=='L' else ('R','R__2_','R__3_'))]
    joints.update(zip(leg+arm,[i+offset for i in (1,4,7,10,16,18,20)]))
    chains.extend([leg,arm])
heads,weights,faces,colors = [asset[k] for k in ('heads','weights','faces','colors')]
names = asset['names'].tolist()
links = []
for chain in chains:
    for i,name in enumerate(chain):
        end = chain[i+1] if i+1<len(chain) else chain[i-1]
        b,c = names.index(name),names.index(end)
        mask = weights[:,b]>0
        local = asset['vertices'][mask]-heads[b]
        links.append((joints[name],joints[end],heads[c]-heads[b],mask,local,weights[mask,b,None],i==len(chain)-1))


@dataclass(frozen=True)
class SkinGirth:
    """Radial skin multipliers relative to the stature-scaled mesh."""
    torso: float = 1.
    arm: float = 1.
    leg: float = 1.

    def __post_init__(self):
        values = np.asarray([self.torso, self.arm, self.leg])
        if not np.all(np.isfinite(values) & (values > 0)):
            raise ValueError("Skin girth multipliers must be finite and positive")

    def multiplier(self, joint):
        if joint in (0, 3, 9):
            return self.torso
        if joint in (16, 17, 18, 19):
            return self.arm
        if joint in (1, 2, 4, 5):
            return self.leg
        return 1.


def skin(pose, body_scale, *, girth=SkinGirth(), foot_vertices=None, rigid_vertices=None):
    if foot_vertices is not None and rigid_vertices is not None:
        raise ValueError('Specify one set of skin overrides')
    overrides = rigid_vertices if rigid_vertices is not None else foot_vertices
    result = np.zeros_like(asset['vertices'])
    for start,end,rest,mask,local,w,terminal in links:
        if overrides is not None and start in overrides:
            result[mask] += w*overrides[start][mask]
            continue
        target = pose[end]-pose[start]
        axis = rest/np.linalg.norm(rest)
        direction = target/np.linalg.norm(target)
        cross = np.cross(axis,direction)
        angle = np.arctan2(np.linalg.norm(cross),axis@direction)
        rotation = Rotation.from_rotvec(cross*angle/max(np.linalg.norm(cross),1e-12))
        # Scale along each link to match measured segment lengths. Apply regional girth only across the bone axis.
        along = (local@axis)[:,None]*axis
        axial_scale = 1.48*body_scale if terminal else np.linalg.norm(target)/np.linalg.norm(rest)
        scaled = along*axial_scale+(local-along)*1.48*body_scale*girth.multiplier(start)
        result[mask] += w*(pose[start]+rotation.apply(scaled))
    return result

