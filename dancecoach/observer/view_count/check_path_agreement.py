"""Check whether a majority of eight RGB wrist observations supports one 3D point."""
from itertools import combinations
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"motiongpt/ensemble-pilot"))
from triangulation import triangulate

capture, result = map(Path,sys.argv[1:])
protocol = json.loads((Path(__file__).resolve().parents[2]/"dataset/wrist-patch-refiner/held-out-wave-482/protocol.json").read_text())
limit = protocol["maximum_reprojection_px"]
accuracy = protocol["maximum_wrist_error_cm"]
pred = np.load(result/"predicted-camera-4.npy")[...,20,:2]
with np.load(capture/"packed.npz") as f:
    matrices = f["K"] @ f["cv"]
    pixels = (f["K"] @ np.concatenate((pred,np.ones_like(pred[...,:1])),-1)[...,None])[...,:2,0]
assert pixels.shape[2] == 8
needed = 5
points = np.full((*pixels.shape[:2],3),np.nan)
support = np.zeros(pixels.shape[:-1],bool)

def residuals(point, projections, observations):
    q = projections @ np.r_[point,1.]
    return np.where(q[:,2]>0,np.linalg.norm(q[:,:2]/q[:,2:] - observations,axis=1),np.inf)

for room,tick in np.ndindex(points.shape[:2]):
    p, uv = matrices[room,tick], pixels[room,tick]
    samples = list(zip(p,uv))
    best = (0,-np.inf)
    for a,b in combinations(range(8),2):
        proposal = triangulate([samples[a],samples[b]])
        if proposal is None:
            continue
        errors = residuals(proposal,p,uv)
        mask = errors <= limit
        if mask.sum() < needed:
            continue
        fitted = triangulate([s for s,ok in zip(samples,mask) if ok])
        if fitted is None:
            continue
        errors = residuals(fitted,p,uv)
        mask = errors <= limit
        if mask.sum() < needed:
            continue
        rank = (int(mask.sum()),-float(errors[mask].mean()))
        if rank > best:
            best = rank
            points[room,tick] = fitted
            support[room,tick] = mask
np.savez_compressed(result/"agreement.npz", wrist_world_m=points,inlier_views=support)
with np.load(capture/"packed.npz") as f:
    truth = f["xyz"][:,20]
    raised = truth[:,2] > f["xyz"][:,16,2]
error = 100*np.linalg.norm(points-truth[None],axis=-1)
rows={}
for label, selected in (("all",np.ones_like(raised)),("raised",raised),("lowered",~raised)):
    e=error[:,selected]
    valid=e[np.isfinite(e)]
    rows[label]=dict(total=e.size,accepted=len(valid),within_limit=int((valid<=accuracy).sum()),
                     accepted_mean_cm=float(valid.mean()) if len(valid) else None)
(result/"agreement.json").write_text(json.dumps(dict(required_views=needed,maximum_residual_px=limit,
                                                   accuracy_cm=accuracy,results=rows),indent=2))
