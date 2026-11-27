"""Diagnose frozen development detections and test four-view outlier rejection."""
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parents[1] / "motiongpt/ensemble-pilot"))
from triangulation import triangulate

dest = root / "development-baseline/coverage_v1"
path = dest / "pixels.npy"
assert hashlib.sha256(path.read_bytes()).hexdigest() == (dest / "SHA256SUMS").read_text().split()[0]
rows = [r for r in json.loads((root / "release.json").read_text())["shards"]
        if r["split"] == "development" and r["origin"] == "matched_camera"]
pairs = list(combinations(range(4), 2))
outputs = []
pixels = np.split(np.load(path), len(rows))
for row, detections in zip(rows, pixels, strict=True):
    with np.load(root.parent / row["packed"]) as f:
        ticks = np.linspace(0, len(f["time_s"]) - 1, 24).round().astype(int)
        projection = f["K"][:, ticks] @ f["cv"][:, ticks]
    points = np.full((2, 24, 2, 3), np.nan)
    for room, t, hand in np.ndindex(2, 24, 2):
        cameras = projection[room,t]
        uv = detections[room,t,:,20+hand]
        # Each pair proposes a point. A third agreeing view can reject a bad detection.
        best = np.inf
        for pair in pairs:
            point = triangulate([(cameras[c], uv[c]) for c in pair])
            if point is None:
                continue
            h = cameras @ np.r_[point, 1.]
            if (h[:,2] <= 0).any():
                continue
            residual = np.linalg.norm(h[:,:2] / h[:,2:] - uv, axis=1)
            agree = np.argsort(residual)[:3]
            cost = np.sqrt(np.mean(residual[agree]**2))
            if cost < best:
                refit = triangulate([(cameras[c], uv[c]) for c in agree])
                if refit is not None:
                    points[room,t,hand] = refit
                    best = cost
    outputs.append(points)
frozen = dest / "three-view-consensus.npy"
np.save(frozen, np.stack(outputs))
outputs = np.load(frozen)
all_four = np.load(dest / "world-wrists.npy")[:, -1]
errors = {}
camera_errors = {}
for i, row in enumerate(rows):
    with np.load(root.parent / row["packed"]) as f:
        ticks = np.linspace(0, len(f["time_s"]) - 1, 24).round().astype(int)
        world = f["xyz"][ticks,20:22]
        uv = f["joints_rgb_px"][:,ticks,:,-2:,:]
        masks = []
        for room_name in f["rooms"].tolist():
            folder = (root.parent / row["packed"]).parent
            with np.load(folder / room_name / "joint-view-labels.npz") as labels:
                masks.append(labels["first_surface_class"][ticks,:,-2:])
        classes = np.stack(masks)
        for c, name in enumerate(f["cameras"].tolist()):
            prediction = pixels[i][:,:,c,20:22] / 6
            target = uv[:,:,c]
            valid = ((target >= 0) & (target < [64,48])).all(axis=-1)
            same = np.linalg.norm(prediction-target, axis=-1)
            opposite = np.linalg.norm(prediction-target[:,:,::-1], axis=-1)
            camera_errors.setdefault(name, []).append(np.stack([same[valid],opposite[valid],classes[:,:,c][valid]], axis=-1))
    for method, pred in (("all_four", all_four[i]), ("consensus", outputs[i])):
        errors.setdefault(method, []).extend(np.linalg.norm(pred-world, axis=-1).ravel()*100)
report = dict(wrist_3d={}, camera_2d={}, prediction_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest())
for name, values in errors.items():
    values = np.asarray(values)
    report["wrist_3d"][name] = dict(total=len(values), recovered=int(np.isfinite(values).sum()),
        median_cm=float(np.nanmedian(values)), within_5cm=float(np.mean(values<=5)),
        p95_cm=float(np.nanpercentile(values,95)))
for name, values in camera_errors.items():
    same, opposite, first = np.concatenate(values).T
    report["camera_2d"][name] = dict(in_frame=len(same), mean_px=float(same.mean()),
        room_first=int((first==4).sum()), room_first_mean_px=float(same[first==4].mean()) if (first==4).any() else None,
        subject_first_mean_px=float(same[first==2].mean()) if (first==2).any() else None,
        closer_to_opposite_wrist=float(np.mean(opposite<same)))
(dest / "view-diagnosis.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report,indent=2))
