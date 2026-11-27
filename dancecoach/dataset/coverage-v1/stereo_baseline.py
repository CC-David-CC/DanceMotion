"""Fuse frozen image detections using camera calibration and score reconstructed wrists."""
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parents[1] / "motiongpt/ensemble-pilot"))
from triangulation import triangulate

release = json.loads((root / "release.json").read_text())
rows = [r for r in release["shards"] if r["split"] == "development" and r["origin"] == "matched_camera"]
out = root / "development-baseline"
subsets = list(combinations(range(4), 2)) + [(0, 1, 2, 3)]
for model in ("previous", "coverage_v1", "surface_v1"):
    dest = out / model
    file = dest / "pixels.npy"
    assert hashlib.sha256(file.read_bytes()).hexdigest() == (dest / "SHA256SUMS").read_text().split()[0]
    fixed = np.split(np.load(file), len(rows))
    outputs = []
    for row, px in zip(rows, fixed, strict=True):
        with np.load(root.parent / row["packed"]) as data:
            ticks = np.linspace(0, len(data["time_s"]) - 1, 24).round().astype(int)
            cameras = data["K"][:, ticks] @ data["cv"][:, ticks]
        xyz = np.full((len(subsets), *px.shape[:2], 2, 3), np.nan)
        for s, subset in enumerate(subsets):
            for room, t, hand in np.ndindex(*px.shape[:2], 2):
                point = triangulate([(cameras[room,t,c], px[room,t,c,20+hand]) for c in subset])
                if point is not None:
                    xyz[s,room,t,hand] = point
        outputs.append(xyz)
    np.save(dest / "world-wrists.npy", np.stack(outputs))
report = []
for model in ("previous", "coverage_v1", "surface_v1"):
    for row, xyz in zip(rows, np.load(out / model / "world-wrists.npy"), strict=True):
        with np.load(root.parent / row["packed"]) as data:
            ticks = np.linspace(0, len(data["time_s"]) - 1, 24).round().astype(int)
            truth = data["xyz"][ticks, 20:22]
        for count in (2, 4):
            selected = xyz[[i for i, s in enumerate(subsets) if len(s) == count]]
            error = np.linalg.norm(selected - truth, axis=-1) * 100
            valid = np.isfinite(error)
            report.append(dict(model=model, skill=row["skill"], views=count, total=error.size,
                               recovered=int(valid.sum()), median_cm=float(np.nanmedian(error)),
                               p95_cm=float(np.nanpercentile(error, 95)),
                               fraction_within_5cm=float(np.mean(error <= 5))))
(out / "stereo-scores.json").write_text(json.dumps(report, indent=2) + "\n")
