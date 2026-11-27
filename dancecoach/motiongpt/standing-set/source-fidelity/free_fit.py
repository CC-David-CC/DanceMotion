"""Check source keyframe reachability with joint limits before adding floor constraints."""
from pathlib import Path
import json
import xml.etree.ElementTree as ET
import sys
import mujoco as mj
import numpy as np

here=Path(__file__).resolve().parent
motion=here.parents[1]
sys.path.insert(0,str(motion))
from leg_feasibility import planar_leg_bound_cm
from whole_pose_trial import fit
from world_reference import BODIES,reference

root=motion.parents[1]/"dancecoach/dataset/coverage-v1"
out=[]
for row in json.loads((root/"shards.json").read_text()):
    if row["split"]!="train" or row["skill"]!="right-wave":continue
    folder=root/"shards"/row["shard"]
    m=mj.MjModel.from_xml_path(str(folder/"actuated_model.xml"))
    ids=[m.body("body_"+j).id for j in BODIES]
    with np.load(folder/"motion.npz") as f:
        times,target=reference(m,f["positions_y_up"],20)
    lower_bound=planar_leg_bound_cm(m,target)
    if "--axial" in sys.argv:
        xml=ET.parse(folder/"actuated_model.xml")
        for side in ("left","right"):
            ankle=xml.find(f'.//body[@name="body_{side}_ankle"]')
            ankle.insert(0,ET.Element("joint",dict(name=f"diagnostic_{side}_yaw",type="hinge",axis="0 0 1",
                limited="true",range="-0.349066 0.349066")))
        m=mj.MjModel.from_xml_string(ET.tostring(xml.getroot(),encoding="unicode"))
        ids=[m.body("body_"+j).id for j in BODIES]
    q=fit(m,ids,target,False,False,False)
    data=mj.MjData(m)
    actual=[]
    for pose in q:
        data.qpos[:]=pose
        mj.mj_kinematics(m,data)
        actual.append(data.xpos[ids].copy())
    e=np.linalg.norm(actual-target,axis=-1)*100
    i,j=np.unravel_index(e.argmax(),e.shape)
    out.append(dict(build=row["build"],frames=len(q),original_rig_plane_bound_peak_cm=float(lower_bound.max()),
                    original_rig_frames_ruled_out=int((lower_bound>=1).sum()),peak_cm=float(e.max()),initial_cm=float(e[0].max()),worst_landmark=BODIES[j],
                    worst_time_s=float(times[i]),frames_under_1cm=int((e.max(1)<1).sum()),
                    joint_peaks_cm=dict(zip(BODIES,e.max(0).tolist()))))
(here/("free-fit-axial.json" if "--axial" in sys.argv else "free-fit.json")).write_text(json.dumps(out,indent=2)+"\n")
for r in out:print(r["build"],r["peak_cm"],r["initial_cm"],r["worst_landmark"],r["frames_under_1cm"])
