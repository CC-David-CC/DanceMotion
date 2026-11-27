"""Compare the live Page 10 projected wrist measure with synchronized MuJoCo states."""
import json
from pathlib import Path
import sys

import numpy as np
from selenium import webdriver
from selenium.webdriver.chrome.service import Service

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "observer/single_view"))
from triangulate import reconstruct


def summarize(values, truth, times):
    valid = np.isfinite(values)
    errors = np.abs(values[valid] - truth[valid])
    peak = np.nanargmax(values)
    return dict(frames_measured=int(valid.sum()), mean_absolute_error=float(errors.mean()),
                p95_absolute_error=float(np.percentile(errors, 95)), peak=float(values[peak]),
                peak_time_s=float(times[peak]), peak_bias=float(values[peak] - truth.max()))


def relative_height(points, vertical):
    length = np.linalg.norm(np.diff(points, axis=1), axis=2).sum(axis=1)
    return (points[:, 2, vertical] - points[:, 0, vertical]) / length


options = webdriver.ChromeOptions()
options.add_argument("--headless=new")
options.add_argument("--no-sandbox")
report = dict(units="arm lengths", input="MuJoCo states, Blender calibration and projections, saved six-source RGB arm observer predictions", rigs={})
with webdriver.Chrome(service=Service("/snap/bin/chromium.chromedriver"), options=options) as browser:
    browser.get("https://arpa.net.ai/dancecoach/9/live/")
    for path in sorted((root / "motiongpt/standing-set/raise-right").glob("*-body*-scaled-gains/blender-views/calibration-and-joints.json")):
        calibration = json.loads(path.read_text())
        trial = path.parents[1]
        with np.load(trial / "motion.npz") as motion:
            times = motion["time_s"]
            np.testing.assert_allclose(times, calibration["time_s"])
            truth = relative_height(motion["positions_y_up"][:, [17, 19, 21]], 1)
        row = dict(true_peak=float(truth.max()), true_peak_s=float(times[truth.argmax()]))
        pixels = {}
        for name, camera in calibration["views"].items():
            pixels[name] = np.array(camera["pixels"])[:, [17, 19, 21]]
            normalized = pixels[name] / camera["resolution"]
            projected = browser.execute_async_script("""
                const [frames, size, done] = arguments;
                import('./projected-arm.js').then(({projectedArmRise}) => done(frames.map(
                    ([right_shoulder, right_elbow, right_wrist]) =>
                        projectedArmRise({right_shoulder,right_elbow,right_wrist}, 'right', ...size))));
            """, normalized.tolist(), camera["resolution"])
            row[name] = summarize(np.array(projected, dtype=float), truth, times)
        paired = relative_height(reconstruct(pixels, calibration["views"]), 2)
        np.testing.assert_allclose(paired, truth, atol=0.0001)
        row["calibrated_pair"] = summarize(paired, truth, times)
        with np.load(path.parent / "size-test/arm-size-predictions.npz") as predicted:
            indices = predicted["frame_indices"]
            np.testing.assert_allclose(predicted["truth"], truth[indices])
            row["from_images_5hz"] = {
                name: summarize(predicted[name], truth[indices], times[indices])
                for name in ("front", "oblique", "stereo")
            }
        report["rigs"][trial.name] = row
assert len(report["rigs"]) == 2
Path(__file__).with_name("arm-viewpoint.json").write_text(json.dumps(report, indent=2) + "\n")
