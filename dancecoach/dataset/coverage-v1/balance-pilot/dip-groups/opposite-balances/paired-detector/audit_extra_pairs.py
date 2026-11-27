"""Score frozen extra associations against simulated torso positions in original pixels."""
from pathlib import Path
import json

import numpy as np

root = Path(__file__).resolve().parent
def read(name):
    return json.loads((root / name).read_text())

data = np.load(root.parent / "training.npz")
room = list(data["rooms"]).index("rehearsal")
world = data["world_m"][room]
joint_ids = [list(data["joint_names"]).index(name) for name in
             ("left_shoulder", "right_shoulder", "left_hip", "right_hip")]
projection = data["K"][room] @ data["cv"][room]
confirmed = {(f["tick"], a, b) for f in read("rehearsal-orbit-handheld-coverage.json")["frames"]
             for a, b in zip(f["orbit"], f["handheld"]) if None not in (a, b)}
streams = {}
for view, camera, file in [
    ("orbit", "WideOrbit", "rehearsal-orbit-tracks.json"),
    ("handheld", "Handheld", "rehearsal-handheld-established.json"),
]:
    tracks = {(f["tick"], s["id"]): np.array(s["torso"])[:, :2]
              for f in read(file) for s in f["tracks"]}
    streams[view] = list(data["cameras"]).index(camera), tracks

rows = []
for pair in read("rehearsal-blind-pairs.json"):
    tick = pair["tick"]
    if (tick, pair["orbit"], pair["handheld"]) in confirmed:
        continue
    row = dict(pair)
    for view, (camera, tracks) in streams.items():
        P = projection[tick, camera]
        xyz = world[tick][:, joint_ids]
        uvw = xyz @ P[:, :3].T + P[:, 3]
        uv = uvw[:, :, :2] / uvw[:, :, 2:]
        error = np.linalg.norm(uv - tracks[tick, pair[view]], axis=2).mean(axis=1)
        row[view + "_error_px_by_dancer"] = error.tolist()
    rows.append(row)
(root / "rehearsal-extra-pair-audit.json").write_text(json.dumps(rows, indent=2) + "\n")
errors = np.array([[r[v + "_error_px_by_dancer"] for v in streams] for r in rows])
same = errors.argmin(2)[:,0] == errors.argmin(2)[:,1]
print('extras, same closest dancer:', len(rows), sum(same))
print('median best error by view:', np.median(errors.min(2), axis=0))
print('minimum runner-up margin across both views:', np.abs(np.diff(errors, axis=2)).min())
print('same nearest subject with both mean errors < 15px:', sum(same & (errors.min(2).max(1)<15)))
