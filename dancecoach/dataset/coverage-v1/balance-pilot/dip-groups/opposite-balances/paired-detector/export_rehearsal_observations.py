"""Reconstruct observed torsos without loading reference poses or identities."""
import json
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent
def read(name):
    return json.loads((root / name).read_text())

data = np.load(root.parent / "training.npz")
room = list(data["rooms"]).index("rehearsal")
cameras = ["WideOrbit", "Handheld"]
indices = [list(data["cameras"]).index(c) for c in cameras]
projections = (data["K"][room] @ data["cv"][room])[:, indices]
tracks = []
ticks = set()
for file in ["rehearsal-orbit-tracks.json", "rehearsal-handheld-established.json"]:
    records = read(file)
    ticks.update(r["tick"] for r in records)
    tracks.append({(r["tick"], s["id"]): np.array(s["torso"])[:, :2]
                   for r in records for s in r["tracks"]})
timeline = {t: dict(tick=t, time_s=float(data["time_s"][t]), observations=[]) for t in sorted(ticks)}
for pair in read("rehearsal-forward-identities.json"):
    tick = pair["tick"]
    ids = [pair["orbit"], pair["handheld"]]
    pixels = [track[tick, i] for track, i in zip(tracks, ids)]
    joints = []
    for uv in zip(*pixels):
        equations = []
        for (u, v), p in zip(uv, projections[tick]):
            equations.extend((u*p[2]-p[0], v*p[2]-p[1]))
        h = np.linalg.svd(equations)[2][-1]
        xyz = h[:3] / h[3]
        if not np.isfinite(xyz).all():
            raise ValueError(f"Invalid triangulation at tick {tick}")
        joints.append(xyz.tolist())
    timeline[tick]["observations"].append(dict(identity=pair["identity"], camera_track_ids=ids,
        camera_agreement_px=pair["distance_px"], torso_world_m=joints))
out = dict(session="opposite-balances/rehearsal", producer="calibrated-torso-dlt-v1",
           cameras=cameras, joints=["left_shoulder","right_shoulder","left_hip","right_hip"],
           missing="An absent identity has no stereo observation at this tick.",
           frames=list(timeline.values()))
(root / "rehearsal-observed-session.json").write_text(json.dumps(out, indent=2, allow_nan=False)+"\n")
