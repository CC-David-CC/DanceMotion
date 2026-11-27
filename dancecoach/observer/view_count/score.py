"""Fuse calibrated RGB estimates and score every four-, two- and one-camera subset."""
from itertools import combinations
import json
from pathlib import Path
import sys
import numpy as np


def fuse(pred, cv):
    # Each camera contributes a predicted ray and a weak metric depth prior.
    camera_ray = np.concatenate([pred[...,:2], np.ones_like(pred[...,2:])],axis=-1)
    rotation = cv[...,:3]
    rays = np.einsum("...ab,...ja->...jb",rotation,camera_ray)
    origin = -np.einsum("...ab,...a->...b",rotation,cv[...,3])[...,None,:]
    point = origin + rays * pred[...,2:]
    unit = rays / np.linalg.norm(rays,axis=-1,keepdims=True)
    weight = np.eye(3) - .95 * unit[...,None]*unit[...,None,:]
    lhs = weight.sum(axis=2)
    rhs = (weight @ point[...,None]).sum(axis=2)
    return np.linalg.solve(lhs,rhs)[...,0]


def metrics(estimate, truth):
    error = np.linalg.norm(estimate-truth,axis=-1)*100
    wrist = error[...,21]
    raised = (truth[...,21,2]-truth[...,17,2] > 0)
    raised = np.broadcast_to(raised, wrist.shape)
    return dict(raised_wrist_mean_cm=float(wrist[raised].mean()) if raised.any() else None,
                raised_frames_per_room=int(raised.reshape(-1,raised.shape[-1])[0].sum()),
                mean_joint_cm=float(error.mean()),mean_right_wrist_cm=float(wrist.mean()),
                p95_right_wrist_cm=float(np.percentile(wrist,95)),within_5cm=float((wrist<=5).mean()))


def main(folder):
    with np.load(folder/"train.npz") as train, np.load(folder/"held-out.npz") as test:
        assert str(train["group"]) != str(test["group"])
        names = test["cameras"].tolist()
        truth = test["xyz"][None,...]
        out = dict(train_group=str(train["group"]),test_group=str(test["group"]),
                   test_poses=truth.shape[1],rooms=test["rooms"].tolist(),
                   constant_train_pose=metrics(train["xyz"].mean(0), truth),branches={})
        train_pose = train["xyz"]
        sample = np.linspace(0,len(train_pose)-1,len(test["time_s"]))
        lower = sample.astype(int)
        alpha = (sample-lower)[:,None,None]
        phase_pose = train_pose[lower]*(1-alpha)+train_pose[np.minimum(lower+1,len(train_pose)-1)]*alpha
        out["known_clip_duration_phase_baseline"] = metrics(phase_pose,truth)
        for count in (2,4):
            pred = np.load(folder/"weights"/f"predicted-camera-{count}.npy")
            rows = {}
            for size in (4,2,1):
                for subset in combinations(range(4),size):
                    pose = fuse(pred[:,:,subset], test["cv"][:,:,subset])
                    assert np.isfinite(pose).all()
                    rows["+".join(names[i] for i in subset)] = metrics(pose,truth)
            out["branches"][count]=rows
    (folder/"scores.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
