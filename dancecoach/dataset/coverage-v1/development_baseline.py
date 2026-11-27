"""Train on single-person RGB and score a fixed matched-camera development matrix."""
from collections import defaultdict
import json
from pathlib import Path
import hashlib
import subprocess
import sys

import numpy as np
import torch

root = Path(__file__).resolve().parent
observer = root.parents[1] / "observer/view_count"
sys.path.insert(0, str(observer))
from heatmap import fit_arrays

release = json.loads((root / "release.json").read_text())
groups = defaultdict(list)
for row in release["shards"]:
    if row["split"] == "train":
        groups[row["group"]].append(row)
rng = np.random.default_rng(261132)
inputs, labels, first_surfaces = [], [], []
for group, rows in sorted(groups.items()):
    # Every trajectory gets the same number of draws, divided across its rigs and camera designs.
    counts = np.bincount(rng.integers(len(rows), size=2048), minlength=len(rows))
    for row, count in zip(rows, counts, strict=True):
        with np.load(root.parent / row["packed"]) as data:
            rgb = data["rgb"]
            indices = tuple(rng.integers(n, size=count) for n in rgb.shape[:3])
            inputs.append(rgb[indices])
            folder = (root.parent / row["packed"]).parent
            per_room = []
            for room in data["rooms"].tolist():
                with np.load(folder / room / "joint-view-labels.npz") as views:
                    per_room.append(views["first_surface_class"])
            first_surfaces.append(np.isin(np.stack(per_room)[indices], [1, 2]))
            labels.append(data["joints_rgb_px"][indices] / [32., 24.] - 1.)
out = root / "development-baseline"
out.mkdir(exist_ok=True)
fit_arrays(np.concatenate(inputs), np.concatenate(labels), sorted(groups), out / "heatmap.pt", "cuda")
fit_arrays(np.concatenate(inputs), np.concatenate(labels), sorted(groups), out / "surface-heatmap.pt", "cuda",
           supervision=np.concatenate(first_surfaces))
train_rows = [r for rows in groups.values() for r in rows]
(out / "train-sources.json").write_text(json.dumps(
    [dict(shard=r["shard"], sha256=r["sha256"], group=r["group"]) for r in train_rows], indent=2) + "\n")
eval_rows = [r for r in release["shards"] if r["split"] == "development" and r["origin"] == "matched_camera"]
assert len(eval_rows) == 5 and all(r["group"] not in groups for r in eval_rows)
baseline = observer / "planted-baseline/path-coverage/weights/heatmap.pt"
slots = [i for i in range(22) if i not in (13, 14)]
results = []
blind = out / "rgb.npz"
chunks = []
for row in eval_rows:
    with np.load(root.parent / row["packed"]) as data:
        ticks = np.linspace(0, len(data["time_s"]) - 1, 24).round().astype(int)
        chunks.append(data["rgb"][:, ticks])
np.savez(blind, rgb=np.concatenate(chunks), group="development", layout="room,tick,camera")
runtime = Path(sys.executable).resolve().parents[1]
packages = next((Path(sys.prefix) / "lib").glob("python*/site-packages"))
for name, weights in (("previous", baseline), ("coverage_v1", out / "heatmap.pt"), ("surface_v1", out / "surface-heatmap.pt")):
    saved = torch.load(weights, map_location="cpu", weights_only=True)
    assert set(saved["train_groups"]).isdisjoint(r["group"] for r in eval_rows)
    dest = out / name
    dest.mkdir(exist_ok=True)
    cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
           "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
           "--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache", "--proc", "/proc", "--dev", "/dev",
           "--dev-bind", "/dev/nvidia0", "/dev/nvidia0", "--dev-bind", "/dev/nvidiactl", "/dev/nvidiactl",
           "--dev-bind", "/dev/nvidia-uvm", "/dev/nvidia-uvm", "--ro-bind", "/sys", "/sys", "--tmpfs", "/tmp",
           "--ro-bind", runtime, "/runtime", "--ro-bind", packages, "/packages",
           "--ro-bind", observer / "heatmap.py", "/heatmap.py", "--ro-bind", blind, "/rgb.npz",
           "--ro-bind", weights, "/weights.pt", "--bind", dest, "/out", "--setenv", "PYTHONPATH", "/packages",
           "--setenv", "HOME", "/tmp", "--setenv", "OMP_NUM_THREADS", "4",
           "/runtime/bin/python", "/heatmap.py", "infer", "/weights.pt", "/rgb.npz", "/out/pixels.npy"]
    subprocess.run(cmd, check=True)
    (dest / "SHA256SUMS").write_text(hashlib.sha256((dest / "pixels.npy").read_bytes()).hexdigest() + "  pixels.npy\n")

for name in ("previous", "coverage_v1", "surface_v1"):
    predictions = np.load(out / name / "pixels.npy") / 6
    for row, chunk in zip(eval_rows, np.split(predictions, len(eval_rows)), strict=True):
        pred = chunk.reshape(-1, 22, 2)
        with np.load(root.parent / row["packed"]) as data:
            ticks = np.linspace(0, len(data["time_s"]) - 1, 24).round().astype(int)
            uv = data["joints_rgb_px"][:, ticks].reshape(-1, 22, 2)
        valid = ((uv >= 0) & (uv < [64,48])).all(axis=-1)
        distance = np.linalg.norm(pred - uv, axis=-1)
        measures = {}
        for key, joints in (("wrists", [20,21]), ("unique_landmarks", slots)):
            error = distance[:,joints][valid[:,joints]]
            measures[key] = dict(n=len(error), mean_px=float(error.mean()), median_px=float(np.median(error)),
                                 p95_px=float(np.percentile(error,95)))
        results.append(dict(model=name, skill=row["skill"], shard=row["shard"], **measures))
(out / "score.json").write_text(json.dumps(results, indent=2) + "\n")
for name in ("previous", "coverage_v1", "surface_v1"):
    print(name, np.mean([r["wrists"]["mean_px"] for r in results if r["model"] == name]))
