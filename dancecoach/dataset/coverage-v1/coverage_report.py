"""Count geometric observation opportunities across cameras at the same simulation tick."""
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def accumulate(counter, classes):
    # tick, camera, person, landmark. Drop the two duplicated shoulder slots.
    unique = np.delete(classes, [13, 14], axis=-1)
    counter["images"] += unique.shape[0] * unique.shape[1]
    counter["camera_joint_observations"] += unique.size
    counter["outside_view"] += int((unique == 0).sum())
    counter["other_dancer_first"] += int((unique == 3).sum())
    counter["room_first"] += int((unique == 4).sum())
    for name, values in (("all", unique), ("right_wrist", classes[..., -1:])):
        # Same-person first hit is an upper bound on direct joint observability.
        count = np.isin(values, (1, 2)).sum(axis=1)
        counter[name + "_synchronized_targets"] += count.size
        counter[name + "_zero_clear_or_same_person_views"] += int((count == 0).sum())
        counter[name + "_one_clear_or_same_person_view"] += int((count == 1).sum())
        counter[name + "_two_plus_clear_or_same_person_views"] += int((count >= 2).sum())


def main():
    root = Path(__file__).resolve().parent
    release = json.loads((root / "release.json").read_text())
    metrics = defaultdict(Counter)
    for row in release["shards"]:
        folder = (root.parent / row["packed"]).parent
        for room in ("studio", "rehearsal"):
            with np.load(folder / room / "joint-view-labels.npz") as f:
                accumulate(metrics[f"single/{row['split']}"], f["first_surface_class"][:, :, None, :])
    for row in release["multi_person"]:
        folder = (root.parent / row["packed"]).parent
        for room in row["rooms"]:
            with np.load(folder / room / "observations.npz") as f:
                accumulate(metrics[f"pair/{row['split']}"], f["first_surface_class"])
    result = dict(complete=release["complete"], counts=metrics)
    (root / "view-coverage.json").write_text(json.dumps(result, indent=2) + "\n")
    print({name: row["images"] for name, row in metrics.items()})


if __name__ == "__main__":
    main()
