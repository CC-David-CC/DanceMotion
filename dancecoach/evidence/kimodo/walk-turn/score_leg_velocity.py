"""Compare first-step command and realization, and score the full walk on each rig."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

here = Path(__file__).resolve().parent
names = json.loads((here.parents[1] / "page6/run-leap/skeleton.json").read_text())["names"]
with np.load(here / "motion.npz") as source:
    pose = source["posed_joints"]
goal = (pose[-1, 0] - pose[0, 0])[[2, 0]] * [1, -1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--variant", choices=("leg-velocity", "swing-foot"), default="leg-velocity")
variant_name = parser.parse_args().variant
rows = []
for variant in sorted((here / f"{variant_name}-trials").iterdir()):
    base_name = variant.name.removesuffix("-" + variant_name)
    baseline = (here / "size-trials" if "-body" in base_name else here) / base_name
    for trial in (baseline, variant):
        rig = trial / "actuated_model.xml"
        model = mj.MjModel.from_xml_path(str(rig if rig.exists() else here.parents[3] / "data/mujoco_step66/actuated_model.xml"))
        data = mj.MjData(model)
        def forward(qpos):
            data.qpos[:] = qpos
            mj.mj_forward(model, data)
            return float(data.body("body_right_ankle").xpos[1] - data.body("body_right_hip").xpos[1])

        with np.load(trial / "motion.npz") as run:
            times = run["time_s"]
            frame, = np.flatnonzero(np.isclose(times, .2))
            native = pose[6]
            target = 0.
            for parent, child, link in (("RightLeg", "RightShin", "knee"), ("RightShin", "RightFoot", "ankle")):
                direction = native[names.index(child)] - native[names.index(parent)]
                target += direction[2] / np.linalg.norm(direction) * np.linalg.norm(model.body("body_right_" + link).pos)
            actual = run["realized_qpos"][frame]
            command = run["targets_qpos"][frame]
            loads = run["ground_normal_N_left_right_other"]
            right_load = np.flatnonzero(loads[:, 1] > 1)
            hits = np.flatnonzero(loads[:, 2] > 1)
            travel = run["realized_qpos"][-1, [1, 0]] - model.qpos0[[1, 0]]
            rows.append(dict(trial=str(trial.relative_to(here)), frames=len(times),
                             first_right_sole_load_s=float(times[right_load[0]]) if right_load.size else None,
                             right_ankle_forward_of_hip_at_0_2_s_m=dict(source_resized=float(target),
                             command_upright=forward(command), command_actual_pelvis=forward(np.r_[actual[:7], command[7:]]),
                             realized=forward(actual)), first_nonsole_s=float(times[hits[0]]) if hits.size else None,
                             travel_forward_right_m=travel.tolist(), target_forward_right_m=goal.tolist(),
                             qualified=bool(not hits.size and np.max(abs(travel-goal)) <= .5)))
(here / f"{variant_name}-results.json").write_text(json.dumps(rows, indent=2) + "\n")
