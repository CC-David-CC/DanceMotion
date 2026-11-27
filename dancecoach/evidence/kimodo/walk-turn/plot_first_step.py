"""Plot the standard rig's first right-foot swing and measured sole loads."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).resolve().parent
baseline, = here.glob("actuated-*source-lean-drive-50hz")
variant = here / "swing-foot-trials" / (baseline.name + "-swing-foot")
fig, (reach, load) = plt.subplots(2, 1, figsize=(7, 5), sharex=True, layout="constrained")
with np.load(here / "motion.npz") as clip:
    hip, knee, ankle = clip["posed_joints"][:13, [26, 27, 28]].transpose(1, 0, 2)
    target = sum(length * limb[:, 2] / np.linalg.norm(limb, axis=1)
                 for length, limb in ((.42, knee - hip), (.43, ankle - knee)))
    reach.plot(np.arange(13) / 30, 100 * target, "--", color="black", label="Requested")
for path, label, color in ((baseline, "Original", "#264c99"), (variant, "Swing-foot feedback", "#a84000")):
    with np.load(path / "motion.npz") as replay:
        mask = replay["time_s"] <= .4
        times = replay["time_s"][mask]
        pose = replay["positions_y_up"][mask]
        reach.plot(times, 100 * (pose[:, 2, 2] - pose[:, 8, 2]), ".-", label=label, color=color)
        load.plot(times, replay["ground_normal_N_left_right_other"][mask, 1], ".-", color=color)
reach.axhline(0, color="0.6", linewidth=.8)
reach.set_ylabel("Ankle ahead of hip (cm)")
reach.legend()
load.set_ylabel("Right sole load (N)")
load.set_xlabel("Simulation time (s)")
load.set_xlim(0, .4)
fig.savefig(here.parents[2] / "site/6/walk-turn/first-step.png", dpi=150)
