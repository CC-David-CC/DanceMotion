"""Score all matched development exposures, including wrists outside the crop."""
import json
from pathlib import Path
import sys
from itertools import combinations
import numpy as np

here=Path(__file__).resolve().parent
root=here.parent
sys.path.insert(0,str(root.parents[1]/"motiongpt/ensemble-pilot"))
from triangulation import triangulate
rows=[r for r in json.loads((root/"release.json").read_text())["shards"]
      if r["origin"]=="matched_camera" and r["split"]=="development"]
baseline=np.load(root/"development-baseline/coverage_v1/pixels.npy")[...,-2:,:].reshape(-1,2)
report={}
for method in ("baseline","low","native"):
    pixels=baseline if method=="baseline" else np.load(here/"predictions"/(method+".npy"))
    image_errors=[]
    inside_masks=[]
    world_errors={2:[],4:[]}
    for row,px,center in zip(rows,np.split(pixels,len(rows)),np.split(baseline,len(rows)),strict=True):
        px=px.reshape(2,24,4,2,2)
        with np.load(root.parent/row["packed"]) as f:
            ticks=np.linspace(0,len(f["time_s"])-1,24).round().astype(int)
            truth=f["xyz"][ticks,-2:]
            uv=f["joints_rgb_px"][:,ticks,:,-2:]*6
            cameras=f["K"][:,ticks]@f["cv"][:,ticks]
        delta=uv-(np.floor(center.reshape(px.shape))-32)
        inside_masks.append(((delta>=0)&(delta<64)).all(axis=-1))
        image_errors.append(np.linalg.norm(px-uv,axis=-1))
        for n in (2,4):
            for subset in combinations(range(4),n):
                for room,t,hand in np.ndindex(2,24,2):
                    pt=triangulate([(cameras[room,t,c],px[room,t,c,hand]) for c in subset])
                    world_errors[n].append(np.nan if pt is None else np.linalg.norm(pt-truth[t,hand])*100)
    errors=np.concatenate(image_errors)
    inside=np.concatenate(inside_masks)
    report[method]=dict(in_patch=int(inside.sum()),total=inside.size,mean_in_patch_px=float(errors[inside].mean()),
        mean_outside_patch_px=float(errors[~inside].mean()),mean_native_px=float(errors.mean()),per_camera_px=errors.mean(axis=(0,1,3)).tolist(),
        stereo={n:dict(median_cm=float(np.nanmedian(e)),within_5cm=float(np.mean(np.array(e)<=5)),
                       total=len(e),recovered=int(np.isfinite(e).sum())) for n,e in world_errors.items()})
(here/"results.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report))
