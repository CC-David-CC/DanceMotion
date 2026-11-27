"""Screen a fixed one-second preroll cut; retain exact generated world coordinates and lineage."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--input", default="omni-balance")
parser.add_argument("--output", default="omni-excerpts")
args = parser.parse_args()
root = Path(__file__).resolve().parent
for record in sorted((root/args.input).glob("*/*/generation.json")):
    meta = json.loads(record.read_text())
    start = meta["fps"]
    path = record.with_name("motion.npz")
    folder = root/args.output/record.parents[1].name/(record.parent.name + "-" + record.parents[1].name)
    folder.mkdir(parents=True, exist_ok=True)
    with np.load(path) as source:
        pose = source["positions_y_up"][start:]
        np.savez_compressed(folder/"motion.npz", positions_y_up=pose)
    meta.update(parent_motion=str(path.relative_to(root)), parent_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                first_parent_frame=start, frames=len(pose))
    (folder/"generation.json").write_text(json.dumps(meta, indent=2)+"\n")
