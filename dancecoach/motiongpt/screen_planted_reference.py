"""Measure necessary conditions for fixed toe landmarks before motor simulation."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from world_reference import reference


def per_foot_bounds(toes):
    # Half the distance between any two samples is a lower bound on the
    # worst distance to any fixed point, irrespective of stance placement.
    bounds = []
    for path in toes.transpose(1, 0, 2):
        diameter = max(np.linalg.norm(path[i:] - p, axis=1).max() for i, p in enumerate(path))
        bounds.append(float(50 * diameter))
    return bounds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("rig", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    model = mujoco.MjModel.from_xml_path(str(args.rig))
    rows = []
    for record in sorted(args.bank.rglob("generation.json")):
        motion = record.with_name("motion.npz")
        if not motion.is_file():
            continue
        meta = json.loads(record.read_text())
        with np.load(motion) as data:
            raw = data["positions_y_up"]
        _, resized = reference(model, raw, meta["fps"])
        rows.append(dict(source=str(record.parent.relative_to(args.bank)), prompt=meta.get("prompt"),
                         raw_lower_bound_cm=per_foot_bounds(raw[:, [10, 11]]),
                         rig_lower_bound_cm=per_foot_bounds(resized[:, [10, 11]])))
    args.output.write_text(json.dumps(dict(rig=str(args.rig), units="cm", rows=rows), indent=2)+"\n")


if __name__ == "__main__":
    main()
