"""Replay two camera transport policies on saved per-view wave detections."""
import json
from functools import lru_cache
from itertools import product

import numpy as np

from count_observed_waves import here, intersect
from stream_wave_counter import StandingWaveCounter

site = here.parents[2] / "site/6"
cameras = json.loads((here / "composed-half-speed/camera-matrices.json").read_text())
matrices = []
for view in ("front", "oblique"):
    camera = cameras[view]
    m = np.array(camera["projection"]) @ camera["world_to_camera"]
    matrices.append(np.stack([(m[0]+m[3])*160, (m[3]-m[1])*160, m[3]]))


def replay(pixels, truth_free_xyz):
    @lru_cache(None)
    def reconstruct(front, oblique):
        result = np.full((4, 3), np.nan)
        if front < 0 or oblique < 0:
            return result
        for joint in range(4):
            uv = [pixels[0, front, joint], pixels[1, oblique, joint]]
            if np.isfinite(uv).all():
                point = intersect(matrices, uv)
                if point is not None:
                    result[joint] = point
        return result

    length = len(truth_free_xyz)
    for tick in range(length):
        np.testing.assert_allclose(reconstruct(tick, tick), truth_free_xyz[tick], equal_nan=True)
    rows = []
    for seed, loss_rate in product((712, 713, 714), (0, .02)):
        rng = np.random.default_rng(seed)
        delivery = np.arange(length) + rng.integers(1, 5, length)
        lost = rng.random(length) < loss_rate
        latest = -1
        ready = 0
        counters = {mode: StandingWaveCounter() for mode in ("matched", "latest", "one_gap")}
        events = {mode: [] for mode in counters}
        for tick in range(length):
            # Latest policy uses the front image now, even if the oblique image is old.
            for capture in range(max(0, tick-4), tick):
                if not lost[capture] and delivery[capture] <= tick:
                    latest = max(latest, capture)
            # Matched policy processes capture times in order and expires gaps after four ticks.
            ready = max(ready, tick + 4 if lost[tick] else int(delivery[tick]))
            for mode, index, available in (("latest", latest, tick),
                                           ("matched", -1 if lost[tick] else tick, ready),
                                           ("one_gap", -1 if lost[tick] else tick, ready)):
                if mode == "one_gap" and lost[tick]:
                    counters[mode].missing_packet()
                    continue
                pair = counters[mode].observe(reconstruct(tick, index))
                if pair:
                    events[mode].append(dict(crossings_s=pair, sample_bounds_s=counters[mode].last_pair_bounds, available_s=available/50,
                                             transport_wait_ms=(available-tick)*20))
        rows.append(dict(seed=seed, loss_rate=loss_rate, dropped=int(lost.sum()), events=events))
    return rows


def main():
    root = here / "arm-heatmap-transfer"
    results = []
    for path in sorted(root.glob("held-*/background-weights/*-arm-flow.npz")):
        with np.load(path) as data:
            runs = replay(data["view_pixels"], data["xyz"])
        results.append(dict(scene=path.parents[1].name, models=path.name.split("-")[0], runs=runs))
    archive = root / "wave-delivery-decisions.json"
    archive.write_text(json.dumps(results, indent=2) + "\n")
    results = json.loads(archive.read_text())
    references = json.loads((site / "wave-streaming-counter.json").read_text())["rows"]
    for row in results:
        reference = next(r["reference"] for r in references if (r["scene"], r["models"]) == (row["scene"], row["models"]))
        row["reference"] = reference
        for run in row["runs"]:
            run["within_100_ms"] = {}
            for mode, events in run["events"].items():
                pairs = [e["crossings_s"] for e in events]
                run["within_100_ms"][mode] = len(pairs)==len(reference) and bool(np.max(np.abs(np.subtract(pairs, reference))) <= .100001)
    report = dict(method="Replay at 50 Hz with front on time and oblique delayed uniformly 1–4 ticks, with 0% or 2% independent loss on that link. Transport acts after per-camera tracking. Three shared schedules across two actuated builds and two frozen model pairs. One_gap keeps excursion state over one missing transport packet and resets on a second loss, missing joints or a lowered wrist. Bounds span the observations bracketing each detected threshold crossing, conditional on continuity. Assumes synchronized capture clocks.", results=results)
    (site / "wave-camera-delivery.json").write_text(json.dumps(report, indent=2) + "\n")
    for mode, rate in product(("matched", "latest", "one_gap"), (0, .02)):
        runs = [run for row in results for run in row["runs"] if run["loss_rate"] == rate]
        print(mode, rate, sum(len(run["events"][mode]) == 2 for run in runs), sum(run["within_100_ms"][mode] for run in runs))


if __name__ == "__main__":
    main()
