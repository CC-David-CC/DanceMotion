"""Evaluator-only wrist error decomposition on the frozen planted benchmark."""
from itertools import combinations
from pathlib import Path
import json
import sys

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from score import fuse

root = here.parents[2] / "dataset/planted-capture"
rows = json.loads((root / "dataset.json").read_text())["rows"]
cells = []
for row in rows:
    if row["split"] != "held_out":
        continue
    group = row["group"]
    with np.load(root / row["packed"]) as data:
        xyz = data["xyz"][:, 20:22]
        cv, k = data["cv"], data["K"]
        names, rooms = data["cameras"].tolist(), data["rooms"].tolist()
    uv = np.load(here / "heatmaps" / group / "pixels.npy")[..., 20:22, :]
    direct = np.load(here / "frozen" / group / "predicted-camera-4.npy")[..., 20:22, :]
    camera = np.einsum("rtcab,tjb->rtcja", cv[..., :3], xyz) + cv[..., 3][..., None, :]
    exact = camera.copy()
    exact[..., :2] /= exact[..., 2:]
    pixels = np.einsum("rtcab,rtcjb->rtcja", k, camera)
    gt_uv = pixels[..., :2] / pixels[..., 2:]
    rays = np.linalg.solve(k[..., None, :, :], np.concatenate([uv, np.ones_like(uv[..., :1])], -1)[..., None])[..., 0]
    prediction = direct.copy()
    prediction[..., :2] = rays[..., :2] / rays[..., 2:]
    own = np.linalg.norm(gt_uv - uv, axis=-1)
    other = np.linalg.norm(gt_uv[..., ::-1, :] - uv, axis=-1)
    for a, b in combinations(range(4), 2):
        cams = [a, b]
        obs, target = prediction[:, :, cams], exact[:, :, cams]
        measured = {}
        for mode in ("observed", "exact_ray_A", "exact_ray_B", "exact_rays", "exact_depth", "exact_all"):
            corrected = obs.copy()
            if mode in ("exact_rays", "exact_all"): corrected[..., :2] = target[..., :2]
            if mode in ("exact_depth", "exact_all"): corrected[..., 2] = target[..., 2]
            if mode in ("exact_ray_A", "exact_ray_B"):
                c = int(mode == "exact_ray_B")
                corrected[:, :, c, :, :2] = target[:, :, c, :, :2]
            estimate = fuse(corrected, cv[:, :, cams])
            measured[mode] = np.linalg.norm(estimate - xyz[None], axis=-1) * 100
        assert measured["exact_all"].max() < .001
        for r, room in enumerate(rooms):
            cells.append(dict(take=row["take"], room=room, views=[names[a], names[b]],
                              mean_cm={m:float(v[r].mean()) for m,v in measured.items()},
                              observed_p95_cm=float(np.percentile(measured["observed"][r],95)),
                              mean_pixel_error=[float(own[r,:,c].mean()) for c in cams],
                              nearer_opposite_by_10px=[float((other[r,:,c]+10 < own[r,:,c]).mean()) for c in cams]))
means={mode:float(np.mean([c["mean_cm"][mode] for c in cells])) for mode in cells[0]["mean_cm"]}
report=dict(mean_cm=means,cells=cells)
(here/"two-view-diagnosis.json").write_text(json.dumps(report,indent=2)+"\n")
print(means)
for c in sorted(cells,key=lambda x:-x["mean_cm"]["observed"])[:3]: print(c)
