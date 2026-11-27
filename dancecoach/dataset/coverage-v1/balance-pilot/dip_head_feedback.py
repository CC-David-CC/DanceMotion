"""Encode a physical head direction in the same calibrated convention used during replay."""
from hashlib import sha256
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from omni_alignment import HERE, MOTION
from world_reference import BODIES, SLOTS, calibrated_head, chest_axes, reference, sample, unit_rays


def encode_head(model, poses, actual, neutral):
    # calibrated_head rotates the rig's rest ray by the shortest rotation
    # taking the generator's neutral ray to its observed ray. Invert that
    # operation, accounting for the distinct neutral rays of both skeletons.
    _, ref=reference(model,poses,20)
    chest=chest_axes(ref)
    desired=unit_rays(np.einsum('tji,tj->ti',chest,actual[:,13]-actual[:,12]))
    rest=model.body('body_head').pos.copy()
    rest/=np.linalg.norm(rest)
    axis=np.cross(neutral,rest-desired)
    norm=np.linalg.norm(axis,axis=1)
    for i in np.flatnonzero(norm<1e-10):
        # The two rays coincide or their difference is parallel to neutral.
        basis=np.eye(3)[np.argmin(abs(neutral))]
        axis[i]=np.cross(neutral,basis)
    axis=unit_rays(axis)
    angle=np.arctan2(np.sum(axis*np.cross(rest,desired),axis=1),desired@rest-(axis@rest)**2)
    swing=Rotation.from_rotvec(axis*angle[:,None])
    np.testing.assert_allclose(swing.apply(rest),desired,atol=1e-7)
    direction=np.einsum('tij,tj->ti',chest,swing.apply(neutral))
    lateral=poses[0,2]-poses[0,1]
    lateral[1]=0
    lateral/=np.linalg.norm(lateral)
    up=np.array([0.,1.,0.])
    axes=np.stack([lateral,np.cross(up,lateral),up])
    raw=poses.copy()
    length=np.linalg.norm(raw[:,15]-raw[:,12],axis=1,keepdims=True)
    raw[:,15]=raw[:,12]+length*(direction@axes)
    return raw


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    bank=HERE/'solved-guides'
    parents=json.loads((bank/'lineage.json').read_text())
    assert digest(bank/'guides.npz')==parents['guide_sha256']
    with np.load(bank/'guides.npz') as z:
        paths=z['targets']
        ticks=z['time_s']
    neutral=np.array(json.loads((HERE/'omni-alignment/neutral-head.json').read_text())['neutral_ray'])
    reports=[]
    for i in range(2):
        if i==0:
            parent=parents['left_physics']
            folder=HERE/parent['trial']
            xml=Path(json.loads((folder/'report.json').read_text())['rig'])/'actuated_model.xml'
            archive=folder/'native-poses.npz'
            assert digest(archive)==parent['native_trajectory_sha256']
            rig_hash=parent['physics_sha256']
        else:
            parent=parents['right_control']
            folder=MOTION/parent['trial']
            xml=folder/'actuated_model.xml'
            archive=folder/'motion.npz'
            assert digest(archive)==parent['realized_sha256']
            rig_hash=parent['rig_sha256']
        assert digest(xml)==rig_hash
        model=mj.MjModel.from_xml_path(str(xml))
        with np.load(archive) as z:
            if i==0:
                data=mj.MjData(model)
                ids=[model.body('body_'+s).id for s in BODIES]
                states=z['qpos'][np.rint(ticks/model.opt.timestep).astype(int)]
                world=[]
                for q in states:
                    data.qpos[:]=q
                    mj.mj_kinematics(model,data)
                    world.append(data.xpos[ids].copy())
                world=np.array(world)
            else:
                original=z['positions_y_up'][:,SLOTS][...,[0,2,1]]*[1,-1,1]
                world=sample(z['time_s'],original,z['time_s'][0]+ticks)
        old=paths[i].copy()
        paths[i]=encode_head(model,old,world,neutral)
        np.testing.assert_array_equal(np.delete(old,15,axis=1),np.delete(paths[i],15,axis=1))
        errors=[]
        for pose in (old,paths[i]):
            _,ref=reference(model,pose,20)
            shift=(world[0,[10,11]]-ref[0,[10,11]]).mean(0)
            ref[:,13]=calibrated_head(model,ref,neutral)
            errors.append(100*np.linalg.norm(ref+shift-world,axis=2).max(0))
        reports.append(dict(stance=['left','right'][i],rig_sha256=rig_hash,trajectory_sha256=digest(archive),
                            old_head_cm=errors[0][13],new_head_cm=errors[1][13],new_max_cm=float(errors[1].max()),
                            new_per_joint_cm=dict(zip(BODIES,errors[1].tolist()))))
    out=HERE/'dip-feedback-guides'
    out.mkdir(exist_ok=True)
    np.savez_compressed(out/'guides.npz',targets=paths,time_s=ticks)
    (out/'roundtrip.json').write_text(json.dumps(dict(parent_guides_sha256=parents['guide_sha256'],
        guides_sha256=digest(out/'guides.npz'),checked_frames=len(ticks),records=reports),indent=2)+'\n')
    print([(r['old_head_cm'],r['new_head_cm'],r['new_max_cm']) for r in reports])


if __name__=='__main__':
    main()
