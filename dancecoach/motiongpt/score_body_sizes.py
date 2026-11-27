"""Score physical size trials with the standing-suite gates and baseline-equivalent distances."""
import json
from pathlib import Path

import numpy as np

from run_standing_suite import measure
from body_size import baseline_equivalent_pose

folder = Path(__file__).resolve().parent / "standing-set"
targets = {"stand": "candidates/stand-261125410", "raise-left": "raise-left",
           "raise-right": "raise-right", "open-arms": "candidates/open-arms-261125411",
           "right-wave": "candidates/right-wave-261125420"}
rows = []
for skill, clip in targets.items():
    for trial in sorted((folder / clip).glob("standing-controller-50hz-d450-arm-gravity-body*")):
        report = json.loads((trial / "report.json").read_text())
        with np.load(trial / "motion.npz") as replay:
            pose = replay["positions_y_up"]
            loads = replay["ground_normal_N_left_right_other"]
            times = replay["time_s"]
        scale, ratio = report["body_scale"], report["arm_ratio"]
        # Keep balance travel proportional to stature and arm excursions proportional to arm length.
        equivalent = baseline_equivalent_pose(pose, scale, ratio)
        measurements = measure(skill, equivalent)
        support = (loads[:, :2].sum(axis=1) > 0) & (loads[:, 2] == 0)
        rows.append(dict(skill=skill, trial=str(trial.relative_to(folder)), reach=report["reach"],
                         frames=len(times), body_scale=scale, arm_ratio=ratio, mass_kg=report["mass_kg"],
                         source_sha256=report["target_sha256"], rig_sha256=report["rig_sha256"],
                         first_support_failure_s=None if support.all() else float(times[~support][0]),
                         metric=measure(skill, pose), baseline_equivalent=measurements,
                         passed=bool(support.all() and measurements["in_place"] and measurements["action_pass"])))
(folder / "body-size-results.json").write_text(json.dumps(rows, indent=2) + "\n")
for row in rows:
    print(row["trial"], row["passed"], row["first_support_failure_s"])
