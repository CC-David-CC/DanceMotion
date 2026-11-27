"""Compare immediate and buffered stereo wrist heights on frozen RGB deliveries."""
import json
from pathlib import Path

import numpy as np

from triangulate import reconstruct

folder = Path(__file__).resolve().parent
standing = folder.parents[1] / "motiongpt/standing-set"
report = {}
with np.load(folder / "expanded-async-fusion-evaluation.npz") as saved:
    for skill, shoulder, wrist in (("raise-left", 0, 2), ("raise-right", 1, 3)):
        prefix = skill + "_"
        truth = saved[prefix + "truth_y_up_m"]
        time = saved[prefix + "time_s"]
        np.testing.assert_allclose(np.diff(time), .02, atol=1e-6)
        true_height = truth[:, wrist, 1] - truth[:, shoulder, 1]
        pixels = saved[prefix + "frozen_observer_pixels"]
        trial = ("candidates/raise-left-261125461" if skill == "raise-left" else "held-out-raises/raise-right")
        calibration = standing / trial / "standing-controller-50hz-d450-world-arms2x/blender-views/calibration-and-joints.json"
        cameras = json.loads(calibration.read_text())["views"]
        dropped = saved[prefix + "drop_mask"]
        delay = saved[prefix + "delayed_delivery_frames"]
        frames = np.arange(len(time))
        for camera, name in enumerate(("front", "oblique")):
            key = prefix + name + "_delayed"
            immediate_ids = saved[key + "_source_frames"]
            paired = (immediate_ids >= 0).all(axis=0)
            # Release a target as soon as both exact captures arrive. Abstain
            # after four ticks if either capture was lost.
            both_arrived = ~dropped.any(axis=0) & (delay[camera] <= 4)
            comparable = paired & both_arrived
            methods = {}
            for mode, ids, valid in (
                ("immediate", immediate_ids, paired),
                ("wait_for_match", np.stack((frames, frames)), both_arrived),
            ):
                xyz = reconstruct({v: pixels[i, ids[i, valid]] for i,v in enumerate(("front","oblique"))}, cameras)
                height = np.full(len(time), np.nan)
                height[valid] = xyz[:,wrist,2] - xyz[:,shoulder,2]
                peak = np.nanargmax(height)
                errors = abs(height[comparable] - true_height[comparable]) * 100
                methods[mode] = dict(measured=int(valid.sum()), common_frames=int(comparable.sum()),
                    mean_absolute_error_cm=float(errors.mean()), p95_absolute_error_cm=float(np.percentile(errors,95)),
                    peak_error_cm=float(100*(height[peak]-true_height.max())),
                    true_height_shortfall_at_selected_peak_cm=float(100*(true_height.max()-true_height[peak])),
                    peak_timing_error_ms=round(1000*(time[peak]-time[true_height.argmax()])),
                    mean_added_wait_ms=float(20*delay[camera,valid].mean()) if mode=="wait_for_match" else 0)
            report[key] = dict(total=len(time), **methods)
(folder / "buffered-stereo-peaks.json").write_text(json.dumps(dict(
    setup="Two held-out synthetic raises, supplied calibration, known shared capture ticks, 50 Hz, frozen eight-source RGB predictions. One camera delayed 1-4 ticks and both cameras subject to simulated drops. Common-frame errors compare identical target ticks. Peak metrics include every frame available to each method.",
    cases=report),indent=2)+"\n")
