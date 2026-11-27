"""Compare the new raise in centimeters above the shoulder at matched times."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

bank = Path(__file__).resolve().parent
folder = bank / "raise-left-261126202"
with np.load(folder / "motion.npz") as f:
    source = f["positions_y_up"][:, [16, 18, 20]]
frequency = json.loads((folder / "generation.json").read_text())["fps"]
source_times = np.arange(len(source)) / frequency
fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
rows = []
for index, directory in enumerate(sorted(folder.glob("standing-controller-*"))):
    with np.load(directory / "motion.npz") as f:
        valid = f["time_s"] <= source_times[-1]
        times = f["time_s"][valid]
        joints = f["positions_y_up"][valid][:, [16, 18, 20]]
    lengths = np.linalg.norm(np.diff(joints, axis=1), axis=-1).mean(0)
    sampled = np.array([np.interp(times, source_times, axis) for axis in source.reshape(len(source), 9).T]).T
    segments = np.diff(sampled.reshape(-1, 3, 3), axis=1)
    target = 100 * ((segments[:, :, 1] / np.linalg.norm(segments, axis=2)) * lengths).sum(1)
    actual = 100 * (joints[:, 2, 1] - joints[:, 0, 1])
    label = "Reach-dependent correction" if "reach-taper" in directory.name else "Baseline"
    peak = target.argmax()
    rows.append(dict(controller=label, source_peak_s=float(times[peak]), target_cm=float(target[peak]),
                     realized_at_source_peak_cm=float(actual[peak]), rms_cm=float(np.sqrt(np.mean((target-actual)**2)))))
    if index == 0:
        ax.plot(times, target, color="black", ls="--", label="Generated target, matched arm lengths")
    ax.plot(times, actual, label=label)
ax.set(xlabel="Time (s)", ylabel="Wrist above shoulder (cm)", title="Left arm raise on the third rig")
ax.axhline(0, color=".65", lw=.7)
ax.legend(fontsize=8)
fig.savefig(bank / "left-raise-height.png", dpi=150)
(bank / "left-raise-height.json").write_text(json.dumps(rows, indent=2) + "\n")
