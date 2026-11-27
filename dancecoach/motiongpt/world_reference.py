"""Map a generated 22-landmark motion to fixed-length rig links in world coordinates."""
from pathlib import Path
import argparse
import json

import mujoco as mj
import numpy as np

# The physical rig has one shoulder per side. HumanML collar slots have no separate body.
BODIES = ("pelvis left_hip right_hip lumbar left_knee right_knee thoracic left_ankle "
          "right_ankle chest left_toe right_toe neck head left_shoulder right_shoulder "
          "left_elbow right_elbow left_wrist right_wrist").split()
SLOTS = [0,1,2,3,4,5,6,7,8,9,10,11,12,15,16,17,18,19,20,21]
PARENTS = [-1,0,0,0,1,2,3,4,5,6,7,8,9,12,9,9,14,15,16,17]


def reference(model, source, rate):
    data = mj.MjData(model)
    mj.mj_kinematics(model,data)
    rest = data.xpos[[model.body("body_"+b).id for b in BODIES]]
    lateral = source[0,2]-source[0,1]
    lateral[1] = 0
    lateral /= np.linalg.norm(lateral)
    up = np.array([0.,1.,0.])
    aligned = source[:,SLOTS] @ np.stack([lateral,np.cross(up,lateral),up]).T
    # Use a single stature ratio for root travel. The configured neutral pelvis
    # sets the world origin. Each link uses its own rig length.
    leg = [4,7,5,8]
    stature = sum(np.linalg.norm(rest[j]-rest[PARENTS[j]]) for j in leg) / sum(
        np.linalg.norm(aligned[0,j]-aligned[0,PARENTS[j]]) for j in leg)
    target = np.empty_like(aligned)
    target[:,0] = rest[0] + stature*(aligned[:,0]-aligned[0,0])
    def joint_frame(lateral,vertical):
        x=lateral/np.linalg.norm(lateral,axis=1,keepdims=True)
        y=np.cross(vertical,x)
        y/=np.linalg.norm(y,axis=1,keepdims=True)
        return np.stack([x,y,np.cross(x,y)],axis=2)
    pelvis=joint_frame(aligned[:,2]-aligned[:,1],aligned[:,3]-aligned[:,0])
    chest=joint_frame(aligned[:,15]-aligned[:,14],aligned[:,12]-aligned[:,9])
    rigid={1:pelvis,2:pelvis,3:pelvis,9:chest,12:chest,14:chest,15:chest}
    for j,parent in enumerate(PARENTS[1:],1):
        if j in rigid:
            target[:,j]=target[:,parent]+rigid[j] @ (rest[j]-rest[parent])
            continue
        segment = aligned[:,j] - aligned[:,parent]
        target[:,j] = target[:,parent] + segment/np.linalg.norm(segment,axis=1)[:,None]*np.linalg.norm(rest[j]-rest[parent])
    # Set the world translation once using the initial toe midpoint. This
    # calibrates the stance location and height without tracking later slip.
    target += rest[[10,11]].mean(0)-target[0,[10,11]].mean(0)
    return np.arange(len(source))/rate,target


def unit_rays(vectors):
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(lengths).all() or np.any(lengths < 1e-8):
        raise ValueError("Missing direction in chest or head landmarks")
    return vectors / lengths


def chest_axes(points):
    """World-space columns of the right, forward and up axes of the rig chest."""
    x = unit_rays(points[:,15] - points[:,14])
    y = unit_rays(np.cross(points[:,12] - points[:,9], x))
    return np.stack([x, y, np.cross(x, y)], axis=2)


def head_ray(points):
    delta = points[:,13] - points[:,12]
    local = np.einsum("tji,tj->ti", chest_axes(points), delta)
    return unit_rays(local)


def calibrated_head(model, points, neutral_ray):
    """Transfer the shortest observed head swing; axial twist is unobserved."""
    origin = np.asarray(neutral_ray, dtype=float)
    if origin.shape != (3,) or not np.isclose(np.linalg.norm(origin), 1):
        raise ValueError("Expected a unit chest-local calibration direction")
    ray = head_ray(points)
    cross = np.cross(origin, ray)
    cosine = ray @ origin
    if np.any(1 + cosine < 1e-6):
        raise ValueError("Head direction reversed; the swing axis is ambiguous")
    # Rodrigues rotation mapping the neutral ray onto each observed ray.
    # Apply that rotation to the physical head offset in the neck's rest frame.
    rest = model.body("body_head").pos
    first = np.cross(cross, rest)
    swing = rest + first + np.cross(cross, first) / (1 + cosine[:,None])
    return points[:,12] + np.einsum("tij,tj->ti", chest_axes(points), swing)


def sample(times, target, tick):
    return np.column_stack([np.interp(tick,times,axis) for axis in target.reshape(len(times),-1).T]).reshape(-1,len(BODIES),3)


def audit(trial):
    with np.load(trial.parent/"motion.npz") as f:
        source=f["positions_y_up"]
    report=json.loads((trial/"report.json").read_text())
    model=mj.MjModel.from_xml_path(str(trial/"actuated_model.xml"))
    times,target=reference(model,source,report["source_hz"])
    with np.load(trial/"motion.npz") as f:
        ticks=f["time_s"]
        actual=f["positions_y_up"][:,SLOTS][...,[0,2,1]]*[1,-1,1]
    expected=sample(times,target,ticks)
    errors=np.linalg.norm(expected-actual,axis=-1)
    np.savez_compressed(trial/"world-reference.npz",time_s=ticks,expected_world_m=expected,actual_world_m=actual,landmarks=BODIES)
    # Hip centers have fixed separation on this pelvis. The triangle inequality
    # gives a controller-independent lower bound on the larger endpoint error.
    rest_span=np.linalg.norm(model.body("body_left_hip").pos-model.body("body_right_hip").pos)
    lower_bound=np.abs(np.linalg.norm(expected[:,1]-expected[:,2],axis=-1)-rest_span)/2
    return dict(hip_pair_error_lower_bound_cm=float(100*lower_bound.max()),trial=trial.name,frames=len(ticks),landmarks=len(BODIES),
                passes=bool(np.all(errors<.01)),peak_cm=100*errors.max(),final_peak_cm=100*errors[-1].max(),
                per_landmark={name:dict(mean_cm=float(100*errs.mean()),peak_cm=float(100*errs.max()),final_cm=float(100*errs[-1]))
                              for name,errs in zip(BODIES,errors.T)})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    rows=[dict(skill=r["skill"],build=r["build"],**audit(Path(__file__).resolve().parent/r["trial"]))
          for r in json.loads(a.suite.read_text())]
    a.out.write_text(json.dumps(rows,indent=2)+"\n")
