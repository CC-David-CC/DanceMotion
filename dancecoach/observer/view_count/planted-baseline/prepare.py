"""Build source-disjoint training and RGB-only prediction inputs from the published split."""
import json
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
root = here.parents[2]/"dataset/planted-capture"
rows = json.loads((root/"dataset.json").read_text())["rows"]
assert len({r["group"] for r in rows}) == len(rows)
train = {key: [] for key in ("rgb","cv","xyz")}
groups = []
blind = here/"blind"
blind.mkdir(exist_ok=True)
for row in rows:
    with np.load(root/row["packed"]) as data:
        assert row["group"] == str(data["group"])
        assert data["cameras"].tolist() == ["Fixed","Moving","Side","RearDiagonal"]
        if row["split"] == "train":
            groups.append(row["group"])
            for key in train:
                train[key].append(data[key])
        elif row["split"] == "held_out":
            rgb = data["rgb"]
            np.savez_compressed(blind/(row["group"]+".npz"), rgb=rgb,layout=rgb.shape[:3],group=row["group"])
        else:
            raise ValueError(row["split"])
np.savez_compressed(here/"train.npz",group=groups,cameras=row["cameras"],
    **{k:np.concatenate(v,axis=0 if k=="xyz" else 1) for k,v in train.items()})
