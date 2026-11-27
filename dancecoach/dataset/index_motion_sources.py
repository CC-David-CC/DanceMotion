"""Group MotionGPT generation records by identical decoded, timed joint trajectories."""
import hashlib
import json
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
groups = {}
for path in sorted((root / "motiongpt").rglob("generation.json")):
    metadata = json.loads(path.read_text())
    with np.load(path.with_name("motion.npz")) as motion:
        positions = np.ascontiguousarray(motion["positions_y_up"], dtype="<f8")
    if positions.shape != (metadata["frames"], 22, 3) or not np.isfinite(positions).all():
        raise ValueError(f"Invalid joint trajectory in {path}")
    header = json.dumps([metadata["fps"], list(positions.shape)], separators=(",", ":"))
    digest = hashlib.sha256(header.encode() + b"\n" + positions.tobytes()).hexdigest()
    groups.setdefault(digest, []).append(dict(record=str(path.relative_to(root)),
                                              seed=metadata["seed"], prompt=metadata["prompt"]))
destination = root / "dataset/motion-source-groups.json"
destination.write_text(json.dumps(groups, indent=2, sort_keys=True) + "\n")
print(sum(map(len, groups.values())), "generation records,", len(groups), "distinct timed trajectories")
for members in groups.values():
    if len(members) > 1:
        print([member["record"] for member in members])
