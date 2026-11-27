"""Recompute baseline tracking and knee excursion. Requires NumPy."""
import json
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent
report = json.loads((root / "motion-check.json").read_text())["physics"]
with np.load(root / "trajectory.npz") as samples:
    actual = samples["actual"]
    names = samples["landmarks"].tolist()
    angles = []
    for side in ("left", "right"):
        hip, knee, ankle = (actual[:, names.index(f"{side}_{joint}")]
                            for joint in ("hip", "knee", "ankle"))
        thigh, shin = knee - hip, ankle - knee
        cosine = (thigh * shin).sum(axis=1) / (
            np.linalg.norm(thigh, axis=1) * np.linalg.norm(shin, axis=1))
        angles.append(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
    angles = np.array(angles)
    excursion = (angles - angles[:, :1]).min(axis=0)
    cycles = 0
    bent = False
    for angle in excursion:
        if angle >= 15 and not bent:
            cycles += 1
            bent = True
        elif angle <= 5:
            bent = False
    np.testing.assert_equal(cycles, report["motion"]["bend_cycles"])
    np.testing.assert_allclose(excursion.max(), report["motion"]["peak_bilateral_excursion_deg"], atol=0.001)
    error_cm = 100 * np.linalg.norm(actual - samples["expected"], axis=-1)
    np.testing.assert_allclose(error_cm.max(), report["peak_cm"])
    print(f'{samples["time_s"][-1]:g} s, {cycles} bend, {excursion.max():.2f} degrees, '
          f'{error_cm.max():.3f} cm peak tracking error against the planted plan')
