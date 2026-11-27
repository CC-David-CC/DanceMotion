"""Find exact native image bytes shared across performance-disjoint partitions."""
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

root = Path(__file__).resolve().parent
release = json.loads((root / "release.json").read_text())
seen = {split: Counter() for split in ("train", "development", "test")}
for key, manifest in (("shards", "capture-50hz.json"), ("multi_person", "images.json")):
    for row in release[key]:
        folder = (root.parent / row["packed"]).parent
        for room in ("studio", "rehearsal"):
            images = json.loads((folder / room / manifest).read_text())
            seen[row["split"]].update(image["sha256"] for image in images)
overlap = {}
for a, b in combinations(seen, 2):
    common = sorted(seen[a].keys() & seen[b].keys())
    overlap[f"{a}/{b}"] = dict(shared_hashes=len(common), exposures_in_first=sum(seen[a][h] for h in common),
                              exposures_in_second=sum(seen[b][h] for h in common), hashes=common)
summary = {s: dict(images=sum(counts.values()), unique_pngs=len(counts)) for s, counts in seen.items()}
(root / "image-overlap.json").write_text(json.dumps(dict(summary=summary, pairs=overlap), indent=2) + "\n")
print(summary, {k: v["shared_hashes"] for k, v in overlap.items()})
