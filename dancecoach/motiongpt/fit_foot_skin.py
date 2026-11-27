"""Fit Cesium foot skin to the rig's neutral sole envelope, then use realized rigid transforms."""
import mujoco as mj
import numpy as np
from cesium_skin import asset,heads,names,weights


class FootSkin:
    def __init__(self, model, *, articulated=False):
        self.model=model
        self.data=mj.MjData(model)
        mj.mj_kinematics(model,self.data)
        self.bind=[]
        self.toe_blends = {}
        for side,label,idx in [('left','L',0),('right','R',1)]:
            ankle=model.body('body_'+side+'_ankle').id
            toe=model.body('body_'+side+'_toe').id
            origin=self.data.xpos[ankle].copy()
            vertices=[]
            for geom in range(model.ngeom):
                if model.geom(geom).name.startswith('sole_'+side+'_'):
                    mesh=model.geom_dataid[geom]
                    first=model.mesh_vertadr[mesh]
                    local=model.mesh_vert[first:first+model.mesh_vertnum[mesh]]
                    vertices.append(local@self.data.geom_xmat[geom].reshape(3,3).T+self.data.geom_xpos[geom]-origin)
            sole=np.concatenate(vertices)
            a,b=[names.index(f'leg_joint_{label}_{n}') for n in (3,5)]
            offsets=asset['vertices']-heads[a]
            foot=offsets[(weights[:,a]+weights[:,b])>.45]
            # Preserve the ankle pivot and independently fit heel and toe reach.
            lower,upper=sole.min(0),sole.max(0)
            scale=[np.ptp(sole[:,0])/np.ptp(foot[:,0]),1.,lower[2]/foot[:,2].min()]
            fitted=offsets*scale
            fitted[:,1]*=np.where(offsets[:,1]<0,lower[1]/foot[:,1].min(),upper[1]/foot[:,1].max())
            if articulated:
                pivot = self.data.xpos[model.body('body_'+side+'_mtp').id, 1] - origin[1]
                half_width = .08 * np.ptp(sole[:, 1])
                blend = np.clip((fitted[:, 1] - pivot + half_width) / (2 * half_width), 0., 1.)
                self.toe_blends[7 + idx] = (blend ** 2 * (3 - 2 * blend))[:, None]
            for joint,body in ((7+idx,ankle),(10+idx,toe)):
                local=(fitted+origin-self.data.xpos[body])@self.data.xmat[body].reshape(3,3)
                self.bind.append((joint,body,local))

    def pose(self,qpos):
        self.data.qpos[:]=qpos
        mj.mj_kinematics(self.model,self.data)
        positions = {j:v@self.data.xmat[b].reshape(3,3).T+self.data.xpos[b] for j,b,v in self.bind}
        for ankle, blend in self.toe_blends.items():
            toe = ankle + 3
            surface = positions[ankle] + blend * (positions[toe] - positions[ankle])
            positions[ankle] = positions[toe] = surface
        return positions
