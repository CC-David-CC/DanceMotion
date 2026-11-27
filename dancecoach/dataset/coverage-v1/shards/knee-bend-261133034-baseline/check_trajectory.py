"""Recompute baseline tracking and knee excursion. Requires NumPy."""
import argparse
import json
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--build", choices=("baseline", "small", "large"), default="baseline")
build = parser.parse_args().build
root = Path(__file__).resolve().parent.parent / f"knee-bend-261133034-{build}"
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
    generated_error_cm = 100 * np.linalg.norm(actual - samples["generated"], axis=-1)
    np.testing.assert_allclose(generated_error_cm.max(), report["generated_peak_cm"])
    np.testing.assert_allclose(generated_error_cm[-1].max(), report["generated_final_cm"])
    print(f"{build}: {generated_error_cm.max():.2f} cm peak, "
          f"{generated_error_cm[-1].max():.2f} cm final against the generated motion")
    frame, joint = np.unravel_index(generated_error_cm.argmax(), generated_error_cm.shape)
    pelvis = names.index("pelvis")
    expected = samples["expected"]
    generated = samples["generated"]
    plan_shift = expected[frame, joint] - generated[frame, joint]
    local_actual = actual[frame, joint] - actual[frame, pelvis]
    local_generated = generated[frame, joint] - generated[frame, pelvis]
    print(f'Peak at sample {frame}, {samples["time_s"][frame]:.2f} s, {names[joint]}. '
          f'Planned shift {100 * np.linalg.norm(plan_shift):.2f} cm. '
          f'Pelvis-relative discrepancy {100 * np.linalg.norm(local_actual - local_generated):.2f} cm.')
    left, right = (names.index(side + "_toe") for side in ("left", "right"))
    source_spacing = 100 * np.linalg.norm(generated[:, left] - generated[:, right], axis=1)
    plan_spacing = 100 * np.linalg.norm(expected[:, left] - expected[:, right], axis=1)
    # A rigid alignment preserves pairwise distances. By the triangle
    # inequality at least one toe must miss by half the spacing difference.
    lower_bound = abs(source_spacing - plan_spacing) / 2
    print(f"Initial toe spacing: generated {source_spacing[0]:.2f} cm, "
          f"planned {plan_spacing[0]:.2f} cm. At least one planned toe must "
          f"miss by {lower_bound[0]:.2f} cm initially and by "
          f"{lower_bound.max():.2f} cm at the worst sample under any rigid alignment.")
