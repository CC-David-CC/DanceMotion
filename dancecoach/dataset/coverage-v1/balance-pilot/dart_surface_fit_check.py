"""Measure the rendered crown, shoe height and hand extent against each capture's physical rig."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np


HERE=Path(__file__).resolve().parent


def check(folder):
    model=mujoco.MjModel.from_xml_path(str(folder/"actuated_model.xml"))
    data=mujoco.MjData(model)
    with np.load(HERE.parents[2]/"fixtures/cesium-man/skin.npz") as mesh:
        bones=mesh["names"].tolist()
        head=mesh["weights"][:,bones.index("Skeleton_neck_joint_2")]>.5
        hands=[mesh["weights"][:,bones.index(n)]>.5 for n in ("Skeleton_arm_joint_L__2_","Skeleton_arm_joint_R__3_")]
    with np.load(folder/"geometry.npz") as geom, np.load(folder/"trajectory.npz") as trace:
        times=trace["time_s"]
        np.testing.assert_array_equal(geom["time_s"],times)
        vertices=geom["vertices"]
        qs=trace["qpos"]
        action=json.loads((folder/"generation.json").read_text()).get("action")
        height=None
        if action in ("raise-left","raise-right"):
            j=geom["joint_names"].tolist().index(action.split("-")[1]+"_wrist")
            height=geom["xyz"][:,j,2]
    hc=model.geom("surface_head_volume")
    physical_crown=[]
    exceeds=np.zeros((len(times),2))
    for t,q in enumerate(qs):
        data.qpos[:]=q
        mujoco.mj_kinematics(model,data)
        physical_crown.append(data.geom_xpos[hc.id,2]+hc.size[0])
        for j,side in enumerate(("left","right")):
            wrist=data.xpos[model.body("body_"+side+"_wrist").id]
            fingertip=data.xpos[model.body("body_"+side+"_fingertip").id]
            direction=fingertip-wrist
            direction/=np.linalg.norm(direction)
            # Analytic directional support for each rigid capsule and the palm sphere.
            bounds=[]
            for part in ("wrist_to_"+side+"_palm","palm_to_"+side+"_fingertip","palm_pad"):
                geom=model.geom("surface_"+side+"_"+part)
                center=(data.geom_xpos[geom.id]-wrist)@direction
                half=0.
                if geom.type[0]==mujoco.mjtGeom.mjGEOM_CAPSULE:
                    axis=data.geom_xmat[geom.id].reshape(3,3)[:,2]
                    half=abs(axis@direction)*geom.size[1]
                else:
                    assert geom.type[0]==mujoco.mjtGeom.mjGEOM_SPHERE
                bounds.append(center+half+geom.size[0])
            exceeds[t,j]=((vertices[t,hands[j]]-wrist)@direction).max()-max(bounds)
    visual=vertices[:,head,2].max(axis=1)
    delta=visual-physical_crown
    result=dict(frames=len(times),skin_minus_physical_crown_range_m=[float(delta.min()),float(delta.max())],
        lowest_mesh_vertex_z_range_m=[float(vertices[:,:,2].min()),float(vertices[:,:,2].min(axis=1).max())],
        min_hand_extension_past_physical_hand_along_wrist_to_fingertip_m=exceeds.min(axis=0).tolist(),
        max_hand_extension_past_physical_hand_along_wrist_to_fingertip_m=exceeds.max(axis=0).tolist())
    if height is not None:
        result.update(peak_wrist_over_visual_crown_m=float((height-visual).max()),
                      peak_wrist_over_physical_crown_m=float((height-physical_crown).max()))
    return result


def main(matrix,output):
    records=json.loads(matrix.read_text())["actions"]
    results={}
    for action,builds in records.items():
        results[action]={}
        for build,row in builds.items():
            folder=(HERE/row["inventory"]).parent
            calibrated=check(folder)
            assert max(map(abs,calibrated["skin_minus_physical_crown_range_m"]))<.01
            for key in ("min_hand_extension_past_physical_hand_along_wrist_to_fingertip_m","max_hand_extension_past_physical_hand_along_wrist_to_fingertip_m"):
                assert max(map(abs,calibrated[key]))<.01
            if action.startswith("raise-"):
                assert calibrated["peak_wrist_over_visual_crown_m"]>0
            legacy=folder.parent.parent/"refined-captures"/folder.name
            comparison=dict(physical_head_fit=calibrated)
            if (legacy/"geometry.npz").exists():
                with np.load(folder/"geometry.npz") as new,np.load(legacy/"geometry.npz") as old:
                    for name in ("faces","xyz","time_s"):
                        np.testing.assert_array_equal(new[name],old[name])
                comparison["earlier_skin"]=check(legacy)
            results[action][build]=comparison
    output.write_text(json.dumps(dict(
        method="Crown is the highest vertex with majority head influence. Hand extent compares majority hand vertices and the three physical hand solids along the wrist-to-fingertip ray. Positive excess is visible skin beyond the solids.",
        actions=results),indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    main(args.matrix,args.output)
