"""Disambiguate heatmap peaks across two cameras using calibrated reprojection."""
from itertools import combinations
from pathlib import Path
import json
import numpy as np

here=Path(__file__).resolve().parent
root=here.parent
rows=[r for r in json.loads((root/"release.json").read_text())["shards"]
      if r["origin"]=="matched_camera" and r["split"]=="development"]
pairs=list(combinations(range(4),2))

from stereo_geometry import recover

for model in ("low","native"):
    sets=np.split(np.load(here/"predictions"/(model+"-modes.npy")),len(rows))
    outputs=[]
    for row,modes in zip(rows,sets,strict=True):
        modes=modes.reshape(2,24,4,2,6,3)
        with np.load(root.parent/row["packed"]) as f:
            ticks=np.linspace(0,len(f["time_s"])-1,24).round().astype(int)
            cams=f["K"][:,ticks]@f["cv"][:,ticks]
        outputs.append([[recover(cams[:,:,pair,:,:],modes[:,:,pair[0],:,:k],modes[:,:,pair[1],:,:k])
                         for pair in pairs] for k in (1,6)])
    np.save(here/"predictions"/(model+"-stereo.npy"),outputs)
report={}
for model in ("low","native"):
    outputs=np.load(here/"predictions"/(model+"-stereo.npy"))
    detections=np.split(np.load(here/"predictions"/(model+".npy")),len(rows))
    errors=[]
    image_errors=[]
    for row,points,px in zip(rows,outputs,detections,strict=True):
        with np.load(root.parent/row["packed"]) as f:
            ticks=np.linspace(0,len(f["time_s"])-1,24).round().astype(int)
            errors.append(100*np.linalg.norm(points-f["xyz"][ticks,-2:,:],axis=-1))
            image_errors.append(np.linalg.norm(px.reshape(2,24,4,22,2)[...,-2:,:]-6*f["joints_rgb_px"][:,ticks,:,-2:],axis=-1))
    e=np.stack(errors,axis=1)
    report[model]=dict(wrist_mean_native_px=float(np.mean(image_errors)),stereo={
        str(k):dict(total=v.size,recovered=int(np.isfinite(v).sum()),median_cm=float(np.nanmedian(v)),
                    p95_cm=float(np.nanpercentile(v,95)),within_5cm=float(np.mean(v<=5)))
        for k,v in zip((1,6),e,strict=True)})
(here/"results.json").write_text(json.dumps(report,indent=2)+"\n")
print(report)
