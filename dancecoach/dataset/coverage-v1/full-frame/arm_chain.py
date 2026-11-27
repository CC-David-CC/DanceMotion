"""Joint stereo decoding along the two forearms, upper arms and shoulder span."""
import json
from itertools import combinations
from pathlib import Path
import numpy as np
from stereo_geometry import hypotheses

here=Path(__file__).resolve().parent
root=here.parent
rows=json.loads((root/"release.json").read_text())["shards"]
# Walk from the left wrist to the right wrist through both shoulders.
chain=np.array([20,18,16,17,19,21])
lengths=[]
for row in rows:
    if row["split"]=="train":
        with np.load(root.parent/row["packed"]) as f:
            lengths.append(np.linalg.norm(np.diff(f["xyz"][:,chain],axis=1),axis=-1))
lengths=np.concatenate(lengths)
bounds=np.stack([lengths.min(0),lengths.max(0)])
dev=[r for r in rows if r["split"]=="development" and r["origin"]=="matched_camera"]

def decode(points,cost):
    energy=cost[:,:,0]
    trace=[]
    for j in range(1,len(chain)):
        d=np.linalg.norm(points[:,:,j-1,:,None]-points[:,:,j,None,:],axis=-1)
        outside=np.maximum(bounds[0,j-1]-d,d-bounds[1,j-1]).clip(min=0)
        candidates=energy[...,None]+np.square(outside/.05)/2
        candidates=np.where(np.isfinite(candidates),candidates,np.inf)
        trace.append(candidates.argmin(-2))
        energy=cost[:,:,j]+candidates.min(-2)
    ix=energy.argmin(-1)
    right=np.take_along_axis(points[:,:,-1],ix[...,None,None],axis=-2)[...,0,:]
    for previous in reversed(trace):
        ix=np.take_along_axis(previous,ix[...,None],axis=-1)[...,0]
    left=np.take_along_axis(points[:,:,0],ix[...,None,None],axis=-2)[...,0,:]
    return np.where(np.isfinite(energy.min(-1))[...,None,None],np.stack([left,right],axis=-2),np.nan)

folder=here/"predictions"
for model in ("low","native"):
    outputs=[]
    for modes,row in zip(np.split(np.load(folder/(model+"-arms.npy")),len(dev)),dev,strict=True):
        modes=modes.reshape(2,24,4,6,6,3)[:,:,:,chain-16]
        with np.load(root.parent/row["packed"]) as f:
            ticks=np.linspace(0,len(f["time_s"])-1,24).round().astype(int)
            cams=f["K"][:,ticks]@f["cv"][:,ticks]
        pairs=[]
        for a,b in combinations(range(4),2):
            points,cost=hypotheses(cams[:,:,[a,b]],modes[:,:,a],modes[:,:,b])
            pairs.append(decode(points,cost))
        outputs.append(pairs)
    np.save(folder/(model+"-chain.npy"),outputs)
report=dict(segment_bounds_m=bounds.tolist(),models={})
for model in ("low","native"):
    estimates=np.load(folder/(model+"-chain.npy"))
    independent=np.load(folder/(model+"-stereo.npy"))[:,1]
    errors=[]
    for row,coupled,original in zip(dev,estimates,independent,strict=True):
        with np.load(root.parent/row["packed"]) as f:
            ticks=np.linspace(0,len(f["time_s"])-1,24).round().astype(int)
            truth=f["xyz"][ticks,20:22]
            errors.append(100*np.linalg.norm(np.stack([original,coupled])-truth,axis=-1))
    report["models"][model]={}
    for method,e in zip(("independent","chain"),np.stack(errors,axis=1),strict=True):
        report["models"][model][method]=dict(total=e.size,recovered=int(np.isfinite(e).sum()),median_cm=float(np.nanmedian(e)),
            p95_cm=float(np.nanpercentile(e,95)),within_5cm=float(np.mean(e<=5)))
    chain_errors=np.stack(errors)[:,1]
    by_pair={}
    for i,(a,b) in enumerate(combinations(("WallLow","WallHigh","MobileA","MobileB"),2)):
        e=chain_errors[:,i]
        by_pair[a+"+"+b]=dict(median_cm=float(np.nanmedian(e)),p95_cm=float(np.nanpercentile(e,95)),
                              within_5cm=float(np.mean(e<=5)))
    report["models"][model]["chain"]["by_pair"]=by_pair
(here/"arm-chain-results.json").write_text(json.dumps(report,indent=2)+"\n")
print(report)
