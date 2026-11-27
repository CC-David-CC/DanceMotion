"""Print peak and final generated-to-executed landmark errors for local shards."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("shards", type=Path)
args = parser.parse_args()
writer = csv.writer(sys.stdout)
writer.writerow(["shard", "frames", "peak_cm", "final_cm", "within_1cm",
                 "source_to_plan_peak_cm", "plan_to_actual_peak_cm",
                 "first_source_to_plan_miss_s", "first_source_to_plan_miss_joint",
                 "initial_stance_vector_bound_cm", "any_fixed_spacing_bound_cm"])
for path in sorted(args.shards.glob("*/trajectory.npz")):
    with np.load(path) as trajectory:
        actual = trajectory["actual"]
        source = trajectory["generated"]
        if actual.shape != source.shape or actual.ndim != 3 or actual.shape[-1] != 3:
            raise ValueError(f"Incompatible landmark arrays in {path}")
        error = np.linalg.norm(actual - source, axis=-1) * 100
        if not np.isfinite(error).all():
            raise ValueError(f"Nonfinite landmark error in {path}")
        plan = trajectory["expected"]
        if plan.shape != source.shape or not np.isfinite(plan).all():
            raise ValueError(f"Invalid planned landmarks in {path}")
        plan_error = np.linalg.norm(plan - source, axis=-1) * 100
        tracking_error = np.linalg.norm(actual - plan, axis=-1) * 100
        misses = np.flatnonzero(plan_error.max(axis=1) > 1)
        time, joint = "", ""
        if misses.size:
            frame = misses[0]
            time = trajectory["time_s"][frame]
            joint = trajectory["landmarks"][plan_error[frame].argmax()]
        names = trajectory["landmarks"].tolist()
        toe_vector = source[:, names.index("left_toe")] - source[:, names.index("right_toe")]
        # Endpoint errors add. A fixed initial vector incurs at least half
        # the vector change at one toe, even if both anchors translate.
        initial_bound = 50 * np.linalg.norm(toe_vector - toe_vector[0], axis=1).max()
        # The best constant spacing misses an extreme by half the range.
        # At least one endpoint must absorb half of that spacing error.
        any_spacing_bound = 25 * np.ptp(np.linalg.norm(toe_vector, axis=1))
        writer.writerow([path.parent.name, len(actual), error.max(),
                         error[-1].max(), bool(error.max() <= 1), plan_error.max(),
                         tracking_error.max(), time, joint, initial_bound, any_spacing_bound])
