"""Evaluate whether either image or stereo candidate bank contains an accurate wrist."""
import json
from itertools import combinations
from pathlib import Path
import numpy as np
from stereo_geometry import hypotheses

here=Path(__file__).resolve().parent
root=here.parent
rows=[r for r in json.loads((root/"release.json").read_text())["shards"] if r["split"]=="development" and r["origin"]=="matched_camera"]
chunks=np.split(np.load(here/"predictions/native-modes.npy"),len(rows))
best_3d=[]; nearest_pixel=[]; top_pixel=[]
for row,chunk in zip(rows,chunks,strict=True):
    modes=chunk.reshape(2,24,4,2,6,3)
    with np.load(root.parent/row["packed"]) as f:
        ticks=np.linspace(0,len(f["time_s"])-1,24).round().astype(int)
        cams=f["K"][:,ticks]@f["cv"][:,ticks]
        truth=f["xyz"][ticks,20:22]
        uv=6*f["joints_rgb_px"][:,ticks,:,20:22]
    error=np.linalg.norm(modes[...,:2]-uv[...,None,:],axis=-1)
    nearest_pixel.extend(np.min(np.where(np.isfinite(modes[...,2]),error,np.inf),axis=-1).ravel())
    top_pixel.extend(error[...,0].ravel())
    for a,b in combinations(range(4),2):
        pts,cost=hypotheses(cams[:,:,[a,b]],modes[:,:,a],modes[:,:,b])
        err=100*np.linalg.norm(pts-truth[None,...,None,:],axis=-1)
        best_3d.extend(np.where(np.isfinite(cost),err,np.inf).min(-1).ravel())
e=np.asarray(best_3d)
report=dict(total=e.size,oracle_within_5cm=int((e<=5).sum()),oracle_median_cm=float(np.median(e)),
            oracle_p95_cm=float(np.percentile(e,95)),top_image_median_px=float(np.median(top_pixel)),
            nearest_image_median_px=float(np.median(nearest_pixel)))
(here/"candidate-coverage.json").write_text(json.dumps(report,indent=2)+"\n")
print(report)
