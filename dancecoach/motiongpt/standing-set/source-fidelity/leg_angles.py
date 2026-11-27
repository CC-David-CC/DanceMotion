"""Analytic leg fit: measure how much axial rotation the generated foot direction requires."""
from pathlib import Path
import json
import sys
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

here=Path(__file__).resolve().parent
motion=here.parents[1]
sys.path.insert(0,str(motion))
from world_reference import BODIES,reference
dataset=motion.parents[1]/"dancecoach/dataset/coverage-v1"
unit=lambda v:v/np.linalg.norm(v,axis=-1,keepdims=True)
results=[]
for r in json.loads((dataset/"shards.json").read_text()):
    if r["split"]=="test":continue
    folder=dataset/"shards"/r["shard"]
    tree=ET.parse(folder/"actuated_model.xml")
    for side in ("left","right"):
        ankle=tree.find(f'.//body[@name="body_{side}_ankle"]')
        ankle.insert(0,ET.Element("joint",name="axial_"+side,type="hinge",axis="0 0 1",limited="false"))
    model=mj.MjModel.from_xml_string(ET.tostring(tree.getroot(),encoding="unicode"))
    data=mj.MjData(model)
    mj.mj_kinematics(model,data)
    ids=[model.body("body_"+j).id for j in BODIES]
    rest=data.xpos[ids].copy()
    with np.load(folder/"motion.npz") as f:
        _,target=reference(model,f["positions_y_up"],20)
    # Recover the rigid pelvis orientation from the transverse axis and lumbar offset.
    px=unit(target[:,2]-target[:,1])
    py=unit(np.cross(target[:,3]-target[:,0],px))
    pelvis=Rotation.from_matrix(np.stack([px,py,np.cross(px,py)],axis=-1))
    poses=np.broadcast_to(model.qpos0,(len(target),model.nq)).copy()
    poses[:,:3]=target[:,0]
    poses[:,3:7]=pelvis.as_quat(scalar_first=True)
    angles={}
    for s,side in enumerate(("left","right")):
        thigh=unit(target[:,4+s]-target[:,1+s])
        shin=unit(target[:,7+s]-target[:,4+s])
        normal=np.cross(thigh,shin)
        sine=np.linalg.norm(normal,axis=1)
        assert sine.min()>1e-6
        x=-unit(normal); z=-thigh
        hip=Rotation.from_matrix(np.stack([x,np.cross(z,x),z],axis=-1))
        knee=np.arctan2(sine,(thigh*shin).sum(1))
        tibia=hip*Rotation.from_rotvec(-knee[:,None]*[1,0,0])
        ray=tibia.inv().apply(target[:,10+s]-target[:,7+s])
        origin=rest[10+s]-rest[7+s]
        yaw=np.arctan2(-ray[:,0],ray[:,1])
        pitch=np.arctan2(ray[:,2],np.hypot(ray[:,0],ray[:,1]))-np.arctan2(origin[2],origin[1])
        for name,value in (("joint_"+side+"_hip",(pelvis.inv()*hip).as_quat(scalar_first=True)),
                           ("joint_"+side+"_knee",knee[:,None]),("axial_"+side,yaw[:,None]),
                           ("joint_"+side+"_ankle",pitch[:,None])):
            a=model.joint(name).qposadr[0]
            poses[:,a:a+value.shape[1]]=value
        angles[side]=dict(abs_yaw_peak_deg=float(np.rad2deg(abs(yaw)).max()),abs_yaw_median_deg=float(np.median(np.rad2deg(abs(yaw)))),
                          minimum_knee_bend_deg=float(np.rad2deg(knee.min())))
    legs=[1,2,4,5,7,8,10,11]
    errors=[]
    for q,expected in zip(poses,target,strict=True):
        data.qpos[:]=q
        mj.mj_kinematics(model,data)
        errors.append(np.linalg.norm((data.xpos[ids]-expected)[legs],axis=1))
    peak=float(np.max(errors)*100)
    assert peak<.001,peak
    results.append(dict(skill=r["skill"],seed=r["seed"],build=r["build"],angles=angles,ideal_leg_fk_peak_cm=peak))
(here/"leg-angles.json").write_text(json.dumps(results,indent=2)+"\n")
vals=[a["abs_yaw_peak_deg"] for r in results for a in r["angles"].values()]
print(len(results),min(vals),max(vals),max(r["ideal_leg_fk_peak_cm"] for r in results))
