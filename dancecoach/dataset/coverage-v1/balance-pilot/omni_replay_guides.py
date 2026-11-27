"""Build spatial conditions for OmniControl from two training-side, sole-supported MuJoCo replays."""
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from omni_alignment import HERE,MOTION
from world_reference import PARENTS,SLOTS,reference,sample


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def to_humanml(world,anchor):
    # In a forward-facing HumanML take the lateral direction is anatomical right.
    right=anchor[2]-anchor[1]
    right[1]=0
    right/=np.linalg.norm(right)
    up=np.array([0.,1.,0.])
    axes=np.stack([right,np.cross(up,right),up])
    pose=np.zeros((len(world),22,3))
    physical=np.stack([np.linalg.norm(world[0,j]-world[0,p]) for j,p in enumerate(PARENTS[1:],1)])
    lengths=np.stack([np.linalg.norm(anchor[SLOTS[j]]-anchor[SLOTS[p]]) for j,p in enumerate(PARENTS[1:],1)])
    legs=np.array([4,5,7,8])-1
    scale=lengths[legs].sum()/physical[legs].sum()
    pose[:,0]=(world[:,0]-world[0,0])@axes*scale
    for j,p in enumerate(PARENTS[1:],1):
        ray=(world[:,j]-world[:,p])@axes
        pose[:,SLOTS[j]]=pose[:,SLOTS[p]]+lengths[j-1]*ray/np.linalg.norm(ray,axis=1,keepdims=True)
    pose[:,13:15]=(pose[:,9,None]+pose[:,16:18])*.5
    pose[:,:,1]+=anchor[[10,11],1].mean()-pose[0,[10,11],1].mean()
    return pose


if __name__=="__main__":
    base=HERE/"omni-trunk-physics/timing-source-time-g3-stance-load.json"
    anchor_file=HERE.parent/"shards/stand-261128064-baseline/motion.npz"
    anchor=np.load(anchor_file)["positions_y_up"][0]
    query=np.arange(196)/20
    joints=[0,4,5,7,8,9,10,11]
    conditions=[]
    lineage=[]
    for row in sorted(json.loads(base.read_text()),key=lambda r:r["source"]):
        side=Path(row["source"]).parent.name.split("-")[0]
        run,=row["runs"].values()
        assert run["balance_action_pass"] and run["sole_only_steps"]==run["steps"] and run["ended_on_both_feet"]
        folder=MOTION/run["trial"]
        assert row["rig_sha256"]==digest(folder/"actuated_model.xml")
        with np.load(folder/"motion.npz") as native:
            tick=native["time_s"]
            np.testing.assert_allclose(np.diff(tick),.02,rtol=0,atol=1e-9)
            world=native["positions_y_up"][:,SLOTS][...,[0,2,1]]*[1,-1,1]
        xyz=sample(tick,world,tick[0]+query)
        assert tick[0]+query[-1]<=tick[-1]
        pose=to_humanml(xyz,anchor)
        model=mj.MjModel.from_xml_path(str(folder/"actuated_model.xml"))
        _,decoded=reference(model,pose,20)
        # Register once, then independently measure guide transfer back onto the physical rig.
        translation=(xyz[0,[10,11]]-decoded[0,[10,11]]).mean(axis=0)
        err=np.linalg.norm(xyz[:,joints]-(decoded[:,joints]+translation),axis=2)
        conditions.append(pose)
        lineage.append(dict(stance=side,source=row["source"],source_sha256=row["source_sha256"],trial=run["trial"],
                            realized_sha256=digest(folder/"motion.npz"),rig_sha256=row["rig_sha256"],
                            first_native_time_s=tick[0],last_native_time_s=tick[0]+query[-1],roundtrip_joint_max_cm=(100*err.max(0)).tolist()))
    assert [r["stance"] for r in lineage]==["left","right"]
    out=HERE/"omni-replay-feedback"
    out.mkdir(exist_ok=True)
    np.savez_compressed(out/"guides.npz",targets=np.array(conditions),joints=joints,time_s=query)
    (out/"lineage.json").write_text(json.dumps(dict(anchor_sha256=digest(anchor_file),guides_sha256=digest(out/"guides.npz"),joints=joints,parents=lineage),indent=2)+"\n")
