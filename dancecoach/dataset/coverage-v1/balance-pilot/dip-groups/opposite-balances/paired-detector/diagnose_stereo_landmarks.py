"""Evaluate frozen torso detections with oracle person associations in rehearsal."""
import json
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent
data = np.load(root.parent / "training.npz")
room = list(data["rooms"]).index("rehearsal")
coverage = json.loads((root / "rehearsal-orbit-handheld-coverage.json").read_text())
names = ["left_shoulder", "right_shoulder", "left_hip", "right_hip"]
joints = [list(data["joint_names"]).index(name) for name in names]
truth = data["world_m"][room]
intrinsics = data["K"][room]
extrinsics = data["cv"][room]
report = {}
for camera, key, filename in [
    ("WideOrbit", "orbit", "rehearsal-orbit-tracks.json"),
    ("Handheld", "handheld", "rehearsal-handheld-established.json"),
]:
    cam = list(data["cameras"]).index(camera)
    records = json.loads((root / filename).read_text())
    tracks = {r["tick"]: {s["id"]: s["torso"] for s in r["tracks"]} for r in records}
    errors = []
    swaps = []
    for frame in coverage["frames"]:
        tick = frame["tick"]
        projection = intrinsics[tick, cam] @ extrinsics[tick, cam]
        for dancer, pair in enumerate(zip(frame["orbit"], frame["handheld"])):
            if None in pair:
                continue
            xyz = truth[tick, dancer, joints]
            uvw = xyz @ projection[:, :3].T + projection[:, 3]
            uv = uvw[:, :2] / uvw[:, 2:]
            prediction = np.array(tracks[tick][frame[key][dancer]])[:, :2]
            error = np.linalg.norm(prediction - uv, axis=1)
            flipped = np.linalg.norm(prediction - uv[[1, 0, 3, 2]], axis=1)
            errors.append(error)
            swaps.append(flipped.mean() < error.mean())
    report[camera] = dict(person_ticks=len(errors), median_error_px=dict(zip(names, np.median(errors, axis=0))),
                          lower_error_with_both_pairs_swapped=int(sum(swaps)))
out = json.dumps(report, indent=2)
(root / "rehearsal-stereo-landmark-errors.json").write_text(out + "\n")
print(out)
