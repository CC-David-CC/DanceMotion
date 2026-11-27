"""Pair anonymous torso tracks using calibrated epipolar distances."""
import json
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent
cal = np.load(root.parent / "training.npz")
room = list(cal["rooms"]).index("rehearsal")
cams = [list(cal["cameras"]).index(name) for name in ("WideOrbit", "Handheld")]
K = cal["K"][room]
cv = cal["cv"][room]
streams = []
for file in ["rehearsal-orbit-tracks.json", "rehearsal-handheld-established.json"]:
    streams.append({r["tick"]: r["tracks"] for r in json.loads((root / file).read_text())})

rows = []
for tick in sorted(streams[0].keys() & streams[1].keys()):
    p, q = [K[tick, c] @ cv[tick, c] for c in cams]
    e = q @ np.linalg.svd(p, full_matrices=True)[2][-1]
    x, y, z = e
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    fundamental = cross @ q @ np.linalg.pinv(p)
    candidates = []
    for a in streams[0][tick]:
        for b in streams[1][tick]:
            u, v = [np.column_stack([np.array(s["torso"])[:, :2], np.ones(4)]) for s in (a, b)]
            line_v = u @ fundamental.T
            line_u = v @ fundamental
            residual = abs((v * line_v).sum(axis=1))
            cost = np.median(residual * 0.5 * (1 / np.linalg.norm(line_v[:, :2], axis=1)
                                              + 1 / np.linalg.norm(line_u[:, :2], axis=1)))
            candidates.append((cost, a["id"], b["id"]))
    used_a, used_b = set(), set()
    for cost, i, j in sorted(candidates):
        if cost <= 6 and i not in used_a and j not in used_b:
            rows.append(dict(tick=tick, orbit=i, handheld=j, distance_px=cost))
            used_a.add(i)
            used_b.add(j)
(root / "rehearsal-blind-pairs.json").write_text(json.dumps(rows, indent=2) + "\n")
