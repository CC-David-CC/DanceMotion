"""Export sustained shoe-load targets at camera exposures from a saved one-person replay."""
import argparse
from pathlib import Path

import numpy as np


def support_windows(trajectory, native_poses):
    with np.load(trajectory) as trace, np.load(native_poses) as native:
        times = trace["time_s"]
        native_times = native["time_s"]
        loads = trace["load_N"]
        if loads.shape != (len(native_times) - 1, 3) or not np.isfinite(loads).all():
            raise ValueError("Expected finite left, right and other loads on every native interval")
        np.testing.assert_allclose(np.diff(times), .02, rtol=0, atol=1e-10)
        indices = np.searchsorted(native_times, times - 1e-10)
        np.testing.assert_allclose(native_times[indices], times, rtol=0, atol=1e-10)
        if len(times) < 21 or np.any(np.diff(indices) <= 0):
            raise ValueError("Expected at least 0.4 seconds of synchronized exposures")
        ends = np.arange(20, len(times))
        starts = ends - 20
        labels = [(loads[indices[a]:indices[b], :2] > 10).all(axis=0)
                  for a, b in zip(starts, ends, strict=True)]
    return dict(frame_start=starts, frame_end=ends, sustained_load_above_10N=np.asarray(labels),
                shoe_sides=np.array(["left", "right"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = support_windows(args.trial/"trajectory.npz", args.trial/"native-poses.npz")
    with args.output.open("xb") as output:
        np.savez_compressed(output, **result)
