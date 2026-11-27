"""Render qualified held-out performances with a changed two-camera layout."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from capture import capture, template

shots = []
for view, degrees in (("front", 24), ("orbit", -16)):
    original = next(s for s in template["shots"] if s["view"] == view)
    angle = np.deg2rad(-degrees)
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c,-s,0,0],[s,c,0,0],[0,0,1,0],[0,0,0,1]])
    shots.append(dict(original, world_to_camera_cv=(original["world_to_camera_cv"] @ rotation).tolist()))

mapping = {}
for row in json.loads((here/"results.json").read_text()):
    if not row["qualified"]:
        continue
    folder = here / f"reserved-{row['seed']}"
    sim = folder / "standing-controller-50hz-d450-world-arms2x/motion.npz"
    capture(folder, sim, row, camera_shots=shots)
    for path in sorted((folder/"capture").glob("*/*.png")):
        key = hashlib.sha256(str(path.relative_to(here)).encode()).hexdigest()+".png"
        mapping[key] = dict(clip=folder.name, view=path.parent.name, tick=int(path.stem))
(here/"images.json").write_text(json.dumps(mapping))
