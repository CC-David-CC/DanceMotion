"""Paired offline body-proportion transfer on five previously qualified target clips."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from body_size import baseline_equivalent_pose
from run_standing_suite import measure


def trial(job):
    row, corrected = job
    clip = HERE / row["clip"]
    variant = "-torso-comp0.5-load-scaled-sections-reach-taper" if corrected else ""
    directory = clip / ("standing-controller-50hz-d450" + variant +
                        "-arm-gravity-body0.97-arm1.02-thigh1.08-shin1.04-torso0.94-scaled-gains-reach-aware-ankles")
    directory.mkdir(exist_ok=True)
    command = [sys.executable, HERE.parent / "track_arms.py", "--standing-controller",
               "--standing-target", clip / "motion.npz", "--capture-hz", "50",
               "--lateral-damping", "450", "--arm-gravity", "--body-scale", ".97",
               "--arm-ratio", "1.02", "--thigh-ratio", "1.08", "--shin-ratio", "1.04",
               "--torso-ratio", ".94", "--size-aware-gains", "--reach-aware-ankles"]
    if corrected:
        command += ["--torso-compensation", ".5", "--load-scaled-compensation",
                    "--sole-section-compensation", "--reach-aware-compensation"]
    audit = directory / "step-loads.npz"
    for name, extra in [("rollout", []), ("audit", ["--audit-floor-loads", audit])]:
        with (directory / (name + ".log")).open("w") as log:
            subprocess.run(command + extra, stdout=log, stderr=subprocess.STDOUT, check=True)
    report = json.loads((directory / "report.json").read_text())
    with np.load(directory / "motion.npz") as motion, np.load(audit) as native:
        positions = motion["positions_y_up"]
        np.testing.assert_allclose(native["positions_y_up"], positions, rtol=0, atol=1e-8)
        np.testing.assert_allclose(native["sample_time_s"], motion["time_s"])
        assert native["target_sha256"].item() == report["target_sha256"] == row["source_sha256"]
        action = measure(row["skill"], baseline_equivalent_pose(positions, .97, 1.02))
        sampled = motion["ground_normal_N_left_right_other"]
        loads = native["floor_normal_N"]
        unsupported = loads[:, :2].sum(axis=1) <= 0
        other = loads[:, 2] > 0
        qualified = action["action_pass"] and action["in_place"]
        return dict(skill=row["skill"], corrected=corrected, directory=str(directory.relative_to(HERE)),
                    rig_sha256=report["rig_sha256"], source_sha256=row["source_sha256"],
                    action=action, frames=len(sampled), native_steps=len(loads),
                    no_sole_steps=int(unsupported.sum()), other_floor_steps=int(other.sum()),
                    sampled_pass=bool(qualified and (sampled[:, :2].sum(1)>0).all() and (sampled[:, 2]==0).all()),
                    continuous_pass=bool(qualified and not unsupported.any() and not other.any()),
                    wrist_error_arm_lengths=report["reach"]["mean_wrist_error_arm_lengths"])


if __name__ == "__main__":
    sources = json.loads((HERE / "basic-suite-audit-reach-aware-ankles.json").read_text())
    jobs = [(row, corrected) for row in sources if row["qualified"] for corrected in (False, True)]
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(trial, jobs))
    assert len(rows) == 10 and len({r["rig_sha256"] for r in rows}) == 1
    (HERE / "basic-proportion-transfer.json").write_text(json.dumps(rows, indent=2) + "\n")
    for row in rows:
        print(*(row[k] for k in ("skill", "corrected", "sampled_pass", "continuous_pass", "no_sole_steps", "other_floor_steps")))
