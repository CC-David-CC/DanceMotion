"""Collect the common half-millisecond controller test across the five fixed sources and three rigs."""
import json
from hashlib import sha256
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
BUILDS = ("mri-small", "mri-baseline", "mri-large")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check(row):
    trial = HERE / row["trial"]
    record_path = trial / "impulse-check/500us.json"
    result = json.loads(record_path.read_text())
    native = result["native_motion_check"]
    physical = HERE / native["trial"]
    assert result["original_trial"] == str(trial)
    assert result["plan_sha256"] == digest(trial / "plan.npz") == digest(physical / "plan.npz")
    assert result["original_xml_sha256"] == row["rig_sha256"]
    assert native["source_sha256"] == row["source_sha256"] == digest(HERE / row["source"] / "motion.npz")
    assert result["timestep_s"] == .0005 and native["steps"] == result["steps"] == 20400
    with np.load(physical / "native-poses.npz") as poses, np.load(physical / "trajectory.npz") as trajectory:
        assert len(poses["qpos"]) == native["native_states"] == native["steps"] + 1
        np.testing.assert_allclose(np.diff(poses["time_s"]), result["timestep_s"], atol=1e-11)
        loads = trajectory["load_N"]
        both = (loads[:, :2].min(axis=1) > 0)
        assert int(both.sum()) == native["both_shoes_loaded_steps"]
        assert np.array_equal(np.flatnonzero(~both), np.rint(np.array([e["time_s"] for e in result["events"]]) / result["timestep_s"]).astype(int))
    return dict(source=row["source"], build=row["build"], source_sha256=row["source_sha256"],
                native_audit=str(record_path.relative_to(HERE)), admitted=native["double_support_admission"],
                peak_mm=10*native["peak_error_cm"], final_mm=10*native["final_error_cm"],
                peak_joint=native["peak_joint"], min_left_right_load_N=loads[:, :2].min(axis=0).tolist(),
                steps=native["steps"], both_loaded=int(both.sum()), peak_change_at_camera_ticks_mm=result["peak_change_from_original_50hz_world_mm"],
                first_pose_violation=native["first_pose_violation"], prompt_pass=native["prompt_pass"])


def main():
    selection = json.loads((HERE / "dart-mass-study/261140076/selection.json").read_text())
    evidence = json.loads((HERE / "dart-basic-evidence.json").read_text())
    matrix = {}
    for action, source in selection.items():
        rows = [r for c in evidence["cases"] if c["action"] == action for r in c["trials"] if r["source"] == source]
        assert sorted(r["build"] for r in rows) == sorted(BUILDS)
        matrix[action] = {r["build"]:check(r) for r in rows}
    trials = [r for builds in matrix.values() for r in builds.values()]
    totals = dict(sources=len({r["source_sha256"] for r in trials}), executions=len(trials),
                  admitted=sum(r["admitted"] for r in trials), max_joint_error_mm=max(r["peak_mm"] for r in trials),
                  max_final_error_mm=max(r["final_mm"] for r in trials))
    (HERE / "dart-refined-matrix.json").write_text(json.dumps(dict(timestep_s=.0005, controller=evidence["controller"],
                                                                   selection=selection, totals=totals, actions=matrix),indent=2)+"\n")
    print(totals)


if __name__ == "__main__":
    main()
