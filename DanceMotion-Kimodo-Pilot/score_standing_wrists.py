"""Score target, commanded and realized wrist vectors in the controller's shoulder frame."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np


def compare(folder, rig, pattern="standing-controller-*", output="wrist-comparison.json"):
    with np.load(folder / "motion.npz") as source:
        pose = source["positions_y_up"]
        times = source["time_s"] if "time_s" in source else np.arange(len(pose)) / json.loads((folder/"generation.json").read_text())["fps"]
    lateral = pose[0, 2] - pose[0, 1]
    lateral[1] = 0
    lateral /= np.linalg.norm(lateral)
    up = np.array([0, 1, 0])
    basis = np.stack([lateral, up, np.cross(lateral, up)])
    rows = []
    for trial in sorted(folder.glob(pattern)):
        report = json.loads((trial / "report.json").read_text())
        trial_rig = trial / "actuated_model.xml"
        model = mujoco.MjModel.from_xml_path(str(trial_rig if trial_rig.exists() else rig))
        data = mujoco.MjData(model)
        with np.load(trial / "motion.npz") as sim:
            ticks = sim["time_s"]
            valid = ticks <= times[-1]
            actual = sim["positions_y_up"][valid]
            load = sim["ground_normal_N_left_right_other"]
            row = dict(trial=trial.name, compared_ticks=int(valid.sum()),
                       source_sha256=report["target_sha256"], body_scale=report["body_scale"],
                       arm_length_m=report["reach"]["arm_length_m"],
                       mean_error_arm_lengths=report["reach"]["mean_wrist_error_arm_lengths"],
                       bilateral_sole_only_ticks=int(((load[:,:2].min(1)>0) & (load[:,2]==0)).sum()))
            for i, side in enumerate(("left", "right")):
                desired = np.zeros((len(actual), 3))
                for start, end in [(16+i, 18+i), (18+i, 20+i)]:
                    bone = (pose[:,end] - pose[:,start]) @ basis.T
                    v = np.stack([np.interp(ticks[valid], times, axis) for axis in bone.T],axis=1)
                    length = np.linalg.norm(actual[:,end]-actual[:,start],axis=1).mean()
                    desired += length * v / np.linalg.norm(v,axis=1)[:,None]
                carried = []
                for realized, target in zip(sim["realized_qpos"][valid], sim["targets_qpos"][valid]):
                    data.qpos[:] = realized
                    for joint, width in [("shoulder",4),("elbow",1)]:
                        start = int(model.joint(f"joint_{side}_{joint}").qposadr[0])
                        data.qpos[start:start+width] = target[start:start+width]
                    mujoco.mj_forward(model,data)
                    delta = data.body(f"body_{side}_wrist").xpos - data.body(f"body_{side}_shoulder").xpos
                    carried.append(delta[[0,2,1]] * [1,1,-1])
                realized = actual[:,20+i]-actual[:,16+i]
                error = 100*np.linalg.norm(desired-realized,axis=1)
                np.testing.assert_allclose(error.mean(),100*report["reach"]["mean_wrist_error_m"][i])
                row[side] = dict(mean_cm=error.mean(), p95_cm=np.percentile(error,95), worst_cm=error.max(),
                                 target_to_command_mean_cm=100*np.linalg.norm(desired-carried,axis=1).mean(),
                                 command_to_realized_mean_cm=100*np.linalg.norm(carried-realized,axis=1).mean(),
                                 target_peak_excursion_from_first_cm=100*np.linalg.norm(desired-desired[0],axis=1).max())
        rows.append(row)
    (folder / output).write_text(json.dumps(rows,indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rig",type=Path)
    p.add_argument("folders",nargs="+",type=Path)
    p.add_argument("--pattern", default="standing-controller-*")
    p.add_argument("--output", default="wrist-comparison.json")
    args = p.parse_args()
    for folder in args.folders:
        compare(folder,args.rig,args.pattern,args.output)
