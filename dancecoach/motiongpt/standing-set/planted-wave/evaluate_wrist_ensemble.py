"""Measure whether wrist-only fusion improves both localization and repetition timing."""
import json

import numpy as np
from count_observed_waves import count, here
from stream_wave_counter import StandingWaveCounter

root = here / "arm-heatmap-transfer"
site = here.parents[2] / "site/6"


def observe(folder):
    with np.load(folder / "original-arm-flow.npz") as archive:
        arm = archive["xyz"].copy()
    with np.load(folder / "varied-arm-flow.npz") as archive:
        varied = archive["xyz"][:, 3].copy()
    original = arm[:, 3].copy()
    wrists = np.stack([original, varied])
    present = np.isfinite(wrists).all(axis=2)
    n = present.sum(axis=0)
    blended = np.full_like(original, np.nan)
    total = np.where(present[:, :, None], wrists, 0).sum(axis=0)
    blended[n > 0] = total[n > 0] / n[n > 0, None]
    tracks = dict(original=original, varied=varied, blended=blended)
    pairs = {}
    for name, wrist in tracks.items():
        arm[:, 3] = wrist
        counter = StandingWaveCounter()
        pairs[name] = [pair for frame in arm if (pair := counter.observe(frame)) is not None]
    return tracks, pairs


def trial_for(scene):
    if scene.startswith("bank714"):
        folder = here.parent / "frozen-bank-01/right-wave-261125714"
        pattern = "*d675-arm-gravity*thigh1.1*quadratic-lean"
    elif scene.startswith("held"):
        folder = here / "composed-held-first"
        pattern = "*body0.9*" if scene == "held-thighs" else "*body1.1*"
    else:
        assert scene in ("mesh-gray", "mesh-black")
        folder = here / "composed-half-speed"
        pattern = "*body1.1*"
    trial, = folder.glob(pattern)
    return trial


def main():
    observations = {}
    for file in sorted(root.glob("*/background-weights/original-arm-flow.npz")):
        scene = file.parents[1].name
        tracks, pairs = observe(file.parent)
        np.savez_compressed(file.parent / "ensemble-wrists.npz", **tracks)
        observations[scene] = pairs
    frozen = root / "ensemble-crossings.json"
    frozen.write_text(json.dumps(observations, indent=2) + "\n")
    results = {}
    for scene, pairs in json.loads(frozen.read_text()).items():
        with np.load(trial_for(scene) / "motion.npz") as archive:
            truth = archive["positions_y_up"][:, [16,17,19,21]][:, :, [0,2,1]].copy()
        truth[:, :, 1] *= -1
        reference = [r["crossing_s"] for r in count(truth)["repetitions"]]
        results[scene] = dict(reference=reference, models={})
        with np.load(root / scene / "background-weights/ensemble-wrists.npz") as archive:
            common = np.isfinite(archive["original"]).all(axis=1) & np.isfinite(archive["varied"]).all(axis=1)
            for name, observed in pairs.items():
                error = 100 * np.linalg.norm(archive[name] - truth[:, 3], axis=1)
                ok = len(observed) == len(reference) and np.max(np.abs(np.subtract(reference, observed))) <= .100001
                results[scene]["models"][name] = dict(crossings=observed, timing_pass=bool(ok),
                    coverage=int(np.isfinite(error).sum()), total=len(error), common_frames=int(common.sum()),
                    common_mean_cm=float(error[common].mean()) if common.any() else None, common_p95_cm=float(np.percentile(error[common],95)) if common.any() else None)
    report = dict(method="Hold original shoulders and elbow fixed. Average both reconstructed wrists when available; carry the sole available estimate otherwise. Same-frame means and 95th percentiles use only shared finite frames. Stream each candidate before reading the actuated references. Timing requires every paired crossing within 100 ms.", scenes=results)
    (site / "wave-wrist-ensemble.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for scene, row in results.items():
        print(scene, [(m,v["common_mean_cm"],v["timing_pass"],len(v["crossings"])) for m,v in row["models"].items()])


if __name__ == "__main__":
    main()
