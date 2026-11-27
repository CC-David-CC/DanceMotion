"""Apply fixed wrist blending and elbow fallback to a separate actuated prompt seed."""
import json

import numpy as np

from count_observed_waves import count, here
from evaluate_wrist_ensemble import observe
from stream_wave_counter import StandingWaveCounter


def main():
    root = here / "bank914-camera"
    rows = {}
    for build in ("thighs", "torso"):
        folder = root / f"bank914-{build}" / "background-weights"
        wrists, baseline = observe(folder)
        with np.load(folder / "original-arm-flow.npz") as data:
            xyz = data["xyz"].copy()
        with np.load(folder / "varied-arm-flow.npz") as data:
            alternate = data["xyz"][:, 2]
        missing = ~np.isfinite(xyz[:, 2]).all(axis=1) & np.isfinite(alternate).all(axis=1)
        xyz[:, 3] = wrists["blended"]
        xyz[missing, 2] = alternate[missing]
        counter = StandingWaveCounter()
        pairs = [pair for frame in xyz if (pair := counter.observe(frame)) is not None]
        rows[build] = dict(frames=len(xyz), recovered_elbow_frames=int(missing.sum()),
                           original=baseline["original"], blended=baseline["blended"], fallback=pairs,
                           available_arm_frames=int(np.isfinite(xyz[:,1:]).all(axis=(1,2)).sum()))
    frozen = root / "frozen-decisions.json"
    frozen.write_text(json.dumps(rows, indent=2) + "\n")
    rows = json.loads(frozen.read_text())
    for build, row in rows.items():
        scale = "0.9" if build == "thighs" else "1.1"
        trial, = (here.parent / "frozen-bank-02/right-wave-261125914").glob(f"*body{scale}*")
        with np.load(trial / "motion.npz") as data:
            truth = data["positions_y_up"][:, [16,17,19,21]][:,:,[0,2,1]].copy()
        truth[:,:,1] *= -1
        reference = [r["crossing_s"] for r in count(truth)["repetitions"]]
        row["reference"] = reference
        row["timing_pass"] = {}
        for mode in ("original", "blended", "fallback"):
            pairs = row[mode]
            row["timing_pass"][mode] = len(pairs) == len(reference) and all(
                abs(observed-actual) <= .100001 for pair, ref in zip(pairs, reference)
                for observed, actual in zip(pair, ref))
    report = dict(seed=261125914, method="Separate source motion, two actuated builds, gray 50 Hz stereo with known calibration and first-frame height normalization. Frozen settings from development; exact number of reference pairs and every crossing within 100 ms.", builds=rows)
    (here.parents[2] / "site/6/wave-bank914-camera.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(rows))


if __name__ == "__main__":
    main()
