"""Retrain at fixed source sampling and update budgets with extra training camera poses."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

here=Path(__file__).resolve().parent
project=here.parents[4]
sys.path.insert(0,str(here.parents[1]))
from fit import fit
from heatmap import fit as fit_heatmap

replacements={"raise-right-261127032":811,"stand-261128064":812,"right-wave-261128061":813}
root=project/"dancecoach/dataset/planted-capture"
train={k:[] for k in ("rgb","cv","xyz")}
paths=[];groups=[]
for line in (here.parent/"train-files.txt").read_text().splitlines():
    src=project/line
    with np.load(src) as f:
        data={k:f[k] for k in ("rgb","cv","K","xyz","group","time_s","cameras")}
    name=src.parent.name
    if name in replacements:
        added=root/f"paths-{replacements[name]}-{name}"/"training.npz"
        with np.load(added) as extra:
            for k in ("group","time_s","xyz"):np.testing.assert_array_equal(data[k],extra[k])
            # Make the same image choice for RGB, labels and calibration.
            # Each take keeps its original sampling probability and frame count.
            mask=np.random.default_rng(replacements[name]).random(data["cv"].shape[:3])<.5
            for k in ("rgb","K","cv"):
                data[k][mask]=extra[k][mask]
        src=here/(name+".npz")
        np.savez_compressed(src,**data)
    groups.append(str(data["group"]))
    paths.append(src)
    for k in train:train[k].append(data[k])
out=here/"weights"
out.mkdir(exist_ok=True)
fit(dict(group=groups,cameras=data["cameras"],**{k:np.concatenate(v,axis=0 if k=="xyz" else 1)
                                                  for k,v in train.items()}),out,"cuda")
fit_heatmap(paths,out/"heatmap.pt","cuda")
(out/"arm-lengths.json").write_bytes((here.parent/"weights/arm-lengths.json").read_bytes())
