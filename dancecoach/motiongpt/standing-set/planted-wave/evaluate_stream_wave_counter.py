"""Compare immutable streaming pairs with the clip-wide counter and simulated truth."""
import json

import numpy as np

from count_observed_waves import count, here
from stream_wave_counter import StandingWaveCounter


def main():
    root = here / "arm-heatmap-transfer"
    rows = []
    for path in sorted(root.glob("*/background-weights/*-arm-flow.npz")):
        with np.load(path) as data:
            xyz = data["xyz"]
        counter = StandingWaveCounter()
        pairs = []
        for tick, frame in enumerate(xyz):
            pair = counter.observe(frame)
            if pair is not None:
                assert round(pair[1] * 50) == tick
                pairs.append(pair)
        offline = [r["crossing_s"] for r in count(xyz)["repetitions"]]
        rows.append(dict(scene=path.parents[1].name, models=path.name.split("-")[0],
                         streaming=pairs, offline=offline))
    frozen = root / "streamed-wave-pairs.json"
    frozen.write_text(json.dumps(rows, indent=2) + "\n")
    site = here.parents[2] / "site/6"
    filters = json.loads((site / "wave-filter-comparison.json").read_text())
    references = {r["scene"]: r["reference_crossings_s"] for r in filters["rows"] if r["threshold"] == "fixed"}
    for trial in json.loads((site / "actuated-first-hold.json").read_text())["trials"]:
        references["held-" + trial["build"].split()[-1]] = trial["held"]["crossings_s"]
    rows = json.loads(frozen.read_text())
    for row in rows:
        truth = np.array(references[row["scene"]]).reshape(-1, 2)
        row["reference"] = truth.tolist()
        for key in ("streaming", "offline"):
            pairs = np.asarray(row[key])
            row[key + "_timing_pass"] = bool(pairs.shape == truth.shape and
                                              np.all(np.abs(pairs - truth) <= .100001))
    result = dict(method="Consume 50 Hz stereo joints once, freeze horizontal shoulder axis after five valid samples. Emit pairs at second crossing; missing/low wrist breaks the span. Same fixed 8 cm threshold. Offline comparison uses clip-wide shoulder median. Score every complete pair in order against simulation within 100 ms.", rows=rows)
    (site / "wave-streaming-counter.json").write_text(json.dumps(result, indent=2) + "\n")
    for key in ("offline", "streaming"):
        print(key, sum(r[key + "_timing_pass"] for r in rows), "of", len(rows))
    print("identical", sum(r["streaming"] == r["offline"] for r in rows))


if __name__ == "__main__":
    main()
