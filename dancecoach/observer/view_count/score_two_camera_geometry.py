"""Audit two-camera wrist estimates using image detections and calibration alone."""
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"motiongpt/ensemble-pilot"))
from triangulation import triangulate

out, archive, side = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
wrist = {"left":20,"right":21}[side]
pixels = np.load(out/f"{side}-pixels.npy")[...,wrist,:]
with np.load(archive) as f:
    matrices = f["K"] @ f["cv"]
    names = f["cameras"].tolist()
protocol = json.loads((Path(__file__).resolve().parents[2]/"dataset/wrist-patch-refiner/held-out-wave-482/protocol.json").read_text())
limit = protocol["maximum_reprojection_px"]
pairs = list(combinations(range(len(names)),2))
shape = (*pixels.shape[:2],len(pairs))
points = np.full((*shape,3),np.nan)
residual = np.full(shape,np.inf)
for i,(a,b) in enumerate(pairs):
    for room,tick in np.ndindex(shape[:2]):
        views = matrices[room,tick,[a,b]]
        uv = pixels[room,tick,[a,b]]
        point = triangulate(list(zip(views,uv)))
        if point is None:
            continue
        points[room,tick,i] = point
        q = views @ np.r_[point,1.]
        residual[room,tick,i] = np.linalg.norm(q[:,:2]/q[:,2:]-uv,axis=1).max()
np.savez_compressed(out/f"{side}-stereo.npz",world_m=points,residual_px=residual,pairs=pairs)
with np.load(archive) as f:
    truth = f["xyz"][:,wrist]
error = np.linalg.norm(points-truth[None,:,None,:],axis=-1)*100
report = {}
for i,(a,b) in enumerate(pairs):
    e = error[:,:,i]
    accepted = residual[:,:,i] <= limit
    report[names[a]+"+"+names[b]] = dict(total=e.size,in_front=int(np.isfinite(e).sum()),
        mean_cm=float(np.nanmean(e)),accepted=int(accepted.sum()),
        accepted_within_5cm=int((e[accepted]<=5).sum()),
        accepted_mean_cm=float(e[accepted].mean()) if accepted.any() else None)
(out/f"{side}-stereo.json").write_text(json.dumps(report,indent=2))
