"""Replay a dancer-specific length calibration using only preceding stereo observations."""
import json
from collections import Counter

import numpy as np

from count_observed_waves import count, here

site = here.parents[2] / "site/6"


def calibration(lengths, ages, stop):
    recent = ((ages >= 0) & (ages <= 2)).all(axis=(0, 2))
    valid = recent & np.isfinite(lengths)
    medians = []
    samples = 0
    for start in range(0, stop, 12):
        end = min(start + 12, stop)
        segment = lengths[start:end][valid[start:end]]
        if len(segment) >= 3:
            medians.append(np.median(segment))
            samples += len(segment)
    ready = samples >= 25 and len(medians) >= 3
    return dict(samples=samples, windows=len(medians),
                baseline_m=float(np.median(medians)) if ready else None)


def observe(path):
    with np.load(path) as data:
        xyz = data["xyz"]
        ages = data["view_age_frames"][:, :, 2:4]
    lengths = np.linalg.norm(xyz[:, 3] - xyz[:, 2], axis=1)
    pairs = []
    for event in count(xyz)["repetitions"]:
        times = event["crossing_s"]
        ticks = np.rint(np.array(times) * 50).astype(int)
        before = calibration(lengths, ages, ticks[0])
        history = lengths.copy()
        history[ticks[0]] = np.nan
        record = calibration(history, ages, ticks[1])
        ratios = None
        status = "insufficient history"
        if record["baseline_m"] is not None:
            ratios = (lengths[ticks] / record["baseline_m"]).tolist()
            status = "consistent" if max(abs(value - 1) for value in ratios) <= .20 else "flagged"
        pairs.append(dict(times=times, status=status, ratios=ratios, ready_at_first_crossing=before['baseline_m'] is not None, **record))
    return dict(scene=path.parents[1].name, models=path.name.split("-")[0], pairs=pairs)


def main():
    root = here / "arm-heatmap-transfer"
    rows = [observe(path) for path in sorted(root.glob("*/background-weights/*-arm-flow.npz"))]
    frozen = root / "session-forearm-decisions.json"
    frozen.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    rows = json.loads(frozen.read_text())
    previous = json.loads((site / "wave-forearm-screen.json").read_text())
    lookup = {(r["scene"], r["models"], tuple(p["times"])): p for r in previous["rows"] for p in r["pairs"]}
    summary = Counter()
    for row in rows:
        for pair in row["pairs"]:
            old = lookup.pop((row["scene"], row["models"], tuple(pair["times"])))
            error = old["nearest_reference_pair_max_error_ms"]
            pair.update(reference_error_ms=error, first_second_passed=old["passes"])
            group = "held" if row["scene"].startswith("held-") else "archive"
            timing = "within 100 ms" if error <= 100 else "outside 100 ms"
            summary[f"{group} / {timing} / {pair['status']}"] += 1
    assert not lookup
    report = dict(method="Estimate forearm length at the second crossing in each candidate pair, excluding both crossing samples. Use elbow and wrist detections at most two frames old in both views. Median of 12-frame window medians, at least three measurements per window, three windows and 25 measurements total. Same 20% tolerance and offline candidate counter as prior experiment.", summary=dict(summary), rows=rows)
    (site / "wave-session-forearm.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
