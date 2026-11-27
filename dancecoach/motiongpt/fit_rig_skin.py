"""Register terminal skin segments to the corresponding rigid MuJoCo bodies."""
import mujoco as mj
import numpy as np

from cesium_skin import asset, heads, names, weights
from fit_foot_skin import FootSkin


class RigSkin(FootSkin):
    def __init__(self, model, *, articulated=True, fit_crown=False):
        super().__init__(model,articulated=articulated)
        head=model.geom("surface_head_volume")
        if head.type[0]!=mj.mjtGeom.mjGEOM_SPHERE:
            raise ValueError("Expected a spherical physical head")
        self.head_geom=head.id
        self.head_radius=float(head.size[0])
        self.head_mask=weights[:,names.index("Skeleton_neck_joint_2")]>.5
        rest=asset["vertices"][self.head_mask]
        center=(rest.min(axis=0)+rest.max(axis=0))/2
        fitted=(asset["vertices"]-center)*(2*self.head_radius/np.ptp(rest[:,2]))
        # Preserve the asset's orientation and depth. Keep its hard head surface inside the collision sphere.
        radius=np.linalg.norm(fitted,axis=1,keepdims=True)
        fitted/=np.maximum(1.,radius/self.head_radius)
        if fit_crown:
            # Match the upper cranium to the collision sphere at bind time. A
            # dancer can tilt in any direction while the same mesh stays attached.
            direction=fitted/np.maximum(np.linalg.norm(fitted,axis=1,keepdims=True),1e-12)
            u=np.clip(direction[:,2:3]/.55,0.,1.)
            fitted+=u*u*(3-2*u)*(self.head_radius*direction-fitted)
        self.head_local=fitted@self.data.geom_xmat[head.id].reshape(3,3)
        self.hand_bind=[]
        for side,joint,elbow_bone,hand_bone in (
            ("left",20,"Skeleton_arm_joint_L__3_","Skeleton_arm_joint_L__2_"),
            ("right",21,"Skeleton_arm_joint_R__2_","Skeleton_arm_joint_R__3_"),
        ):
            index=names.index(hand_bone)
            rest=asset["vertices"]-heads[index]
            hand=rest[weights[:,index]>.5]
            reach=np.linalg.norm(hand,axis=1)
            tip=hand[reach>=np.quantile(reach,.95)].mean(axis=0)
            source_basis=self.basis(heads[index]-heads[names.index(elbow_bone)],tip)
            wrist=model.body("body_"+side+"_wrist").id
            palm=model.body("body_"+side+"_palm").id
            finger=model.body("body_"+side+"_fingertip").id
            if model.body_jntnum[palm] or model.body_jntnum[finger]:
                raise ValueError("The rigid hand fit requires fixed palm and fingertip bodies")
            pivot=self.data.xpos[wrist]
            direction=self.data.xpos[finger]-pivot
            target_basis=self.basis(self.data.xpos[palm]-pivot,direction)
            offsets=rest@source_basis@target_basis.T
            axis=direction/np.linalg.norm(direction)
            cap=model.geom("surface_"+side+"_palm_to_"+side+"_fingertip")
            length=np.linalg.norm(direction)+cap.size[0]
            scale=length/(offsets[weights[:,index]>.5]@axis).max()
            local=(offsets*scale)@self.data.xmat[wrist].reshape(3,3)
            self.hand_bind.append((joint,wrist,local))

    @staticmethod
    def basis(first,second):
        length=np.linalg.norm(first)
        if length<1e-10:
            raise ValueError("Cannot fit a zero-length hand segment")
        a=first/length
        perpendicular=second-a*(second@a)
        if np.linalg.norm(perpendicular)<1e-10:
            # A straight wrist-to-fingertip chain does not specify roll.
            axis=np.eye(3)[np.argmin(abs(a))]
            perpendicular=axis-a*(axis@a)
        b=perpendicular/np.linalg.norm(perpendicular)
        return np.column_stack((a,b,np.cross(a,b)))

    def pose(self,qpos):
        rigid=super().pose(qpos)
        rigid[15]=self.head_local@self.data.geom_xmat[self.head_geom].reshape(3,3).T+self.data.geom_xpos[self.head_geom]
        for joint,wrist,local in self.hand_bind:
            rigid[joint]=local@self.data.xmat[wrist].reshape(3,3).T+self.data.xpos[wrist]
        return rigid

    @property
    def crown_z(self):
        return float(self.data.geom_xpos[self.head_geom,2]+self.head_radius)
