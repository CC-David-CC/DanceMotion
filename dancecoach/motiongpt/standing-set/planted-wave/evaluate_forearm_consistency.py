"""Screen candidate wrist crossings using each track's early forearm measurements."""
import json

import numpy as np

from count_observed_waves import count, here

site = here.parents[2] / "site/6"


def screen(track):
    lengths = np.linalg.norm(track[:, 3] - track[:, 2], axis=1)
    early = lengths[:50]
    early = early[np.isfinite(early)]
    baseline = float(np.median(early)) if len(early) >= 25 else None
    pairs = []
    for event in count(track)["repetitions"]:
        times = event["crossing_s"]
        ratio = lengths[np.rint(np.array(times) * 50).astype(int)] / baseline if baseline else None
        pairs.append(dict(times=times, ratios=ratio.tolist() if ratio is not None else None,
                          passes=bool(ratio is not None and np.all(abs(ratio - 1) <= 0.20))))
    return dict(initial_samples=len(early), baseline_m=baseline, pairs=pairs)


def main():
    rows = []
    for path in sorted((here / "arm-heatmap-transfer").glob("*/background-weights/*-arm-flow.npz")):
        with np.load(path) as data:
            result = screen(data["xyz"])
        rows.append(dict(scene=path.parents[1].name, models=path.name.split("-")[0], **result))

    references = json.loads((site / "wave-filter-comparison.json").read_text())["rows"]
    reference_by_scene = {r["scene"]: r["reference_crossings_s"] for r in references if r["threshold"] == "fixed"}
    for trial in json.loads((site / "actuated-first-hold.json").read_text())["trials"]:
        reference_by_scene["held-" + trial["build"].split()[-1]] = trial["held"]["crossings_s"]
    for row in rows:
        ref = np.array(reference_by_scene[row["scene"]]).reshape(-1, 2)
        for pair in row["pairs"]:
            error = np.max(abs(ref - pair["times"]), axis=1)
            pair["nearest_reference_pair_max_error_ms"] = int(round(1000 * min(error)))
    report = dict(method="Fixed 8 cm crossing counter. Compare both crossing lengths with the median of at least 25 available stereo measurements in the first 50 samples. Flag the pair if either differs by over 20%. Exploratory threshold chosen after inspecting held-torso. Repeated camera/model conditions share motions.", rows=rows)
    (site / "wave-forearm-screen.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
