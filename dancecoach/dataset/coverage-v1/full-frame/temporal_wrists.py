"""Causal wrist tracking with spatial evidence from both arms and camera pairs."""
from itertools import combinations
from pathlib import Path
import sys
import hashlib
import json
import numpy as np
from stereo_geometry import hypotheses

here=Path(__file__).resolve().parent
root=here.parent
rows=json.loads((root/"release.json").read_text())["shards"]
chain=np.array([20,18,16,17,19,21])
lengths=[]
speeds=[]
for row in rows:
    if row["split"]=="train":
        with np.load(root.parent/row["packed"]) as f:
            xyz=f["xyz"][:,chain]
            lengths.append(np.linalg.norm(np.diff(xyz,axis=1),axis=-1))
            speeds.append(np.linalg.norm(np.diff(xyz[:,[0,-1]],axis=0),axis=-1)/np.diff(f["time_s"])[:,None])
lo=np.concatenate(lengths).min(0)
hi=np.concatenate(lengths).max(0)
speed=np.concatenate(speeds)
speed_scale=float(np.percentile(speed[speed>.02],90))

def end_costs(xyz,cost,bounds):
    """Minimize single-frame chain cost conditional on the final wrist candidate."""
    energy=cost[:,:,0]
    for j,(low,high) in enumerate(bounds,1):
        dist=np.linalg.norm(xyz[:,:,j-1,:,None]-xyz[:,:,j,None,:],axis=-1)
        excess=np.maximum(low-dist,dist-high).clip(min=0)
        moves=energy[...,None]+(excess/.05)**2/2
        energy=cost[:,:,j]+np.where(np.isfinite(moves),moves,np.inf).min(-2)
    return energy

def track(xyz,observation,times):
    """Min-sum forward filtering. Each output uses only observations through that tick."""
    output=np.full(xyz.shape[:2]+(3,),np.nan)
    previous=np.zeros_like(observation[:,0])
    for t in range(len(times)):
        score=observation[:,t].copy()
        if t:
            distance=np.linalg.norm(xyz[:,t-1,:,None]-xyz[:,t,None,:],axis=-1)
            tolerance=.03+speed_scale*(times[t]-times[t-1])
            move=np.minimum((distance/tolerance)**2/2,8.)
            move=np.where(np.isfinite(move),move,8.)
            score+=(previous[...,None]+move).min(-2)
        valid=np.isfinite(score).any(-1)
        output[valid,t]=xyz[valid,t,score[valid].argmin(-1)]
        previous=np.zeros_like(score)
        previous[valid]=score[valid]-score[valid].min(-1,keepdims=True)
    return output

dev=[r for r in rows if r["split"]=="development" and r["origin"]=="matched_camera"]
folder=here/"predictions"
dense="--continuous" in sys.argv
if dense:
    folder=here/"continuous/predictions"
counts=[r["images"] if dense else 192 for r in dev]
inputs=np.split(np.load(folder/"native-arms.npy"),np.cumsum(counts)[:-1])
memoryless=[]
estimates=[]
for row,modes in zip(dev,inputs,strict=True):
    modes=modes.reshape(2,-1,4,6,6,3)[:,:,:,chain-16]
    with np.load(root.parent/row["packed"]) as f:
        ticks=np.linspace(0,len(f["time_s"])-1,24).round().astype(int)
        probe=ticks.copy()
        if dense:ticks=np.arange(len(f["time_s"]))
        times=f["time_s"][ticks]
        cams=f["K"][:,ticks]@f["cv"][:,ticks]
    pairs=[]
    independent=[]
    for a,b in combinations(range(4),2):
        xyz,cost=hypotheses(cams[:,:,[a,b]],modes[:,:,a],modes[:,:,b])
        right=end_costs(xyz,cost,zip(lo,hi))
        left=end_costs(xyz[:,:,::-1],cost[:,:,::-1],zip(lo[::-1],hi[::-1]))
        pairs.append(np.stack([track(xyz[:,:,0],left,times),track(xyz[:,:,-1],right,times)],axis=-2))
        if dense:
            wrists=[]
            for j,e in ((0,left),(-1,right)):
                ix=e.argmin(-1)
                point=np.take_along_axis(xyz[:,:,j],ix[...,None,None],axis=-2)[...,0,:]
                wrists.append(np.where(np.isfinite(e.min(-1))[...,None],point,np.nan))
            independent.append(np.stack(wrists,axis=-2)[:,probe])
    if dense:
        np.save(folder/(row["shard"]+"-50hz.npy"),pairs)
        estimates.append(np.stack(pairs)[:,:,probe])
        memoryless.append(independent)
    else:
        estimates.append(pairs)
if dense:np.save(folder/"native-chain.npy",memoryless)
frozen=folder/"native-causal.npy"
np.save(frozen,estimates)
report=dict(speed_scale_m_s=speed_scale,sha256=hashlib.sha256(frozen.read_bytes()).hexdigest(),methods={})
for method in ("chain","causal"):
    positions=np.load(folder/f"native-{method}.npy")
    errors=[]; changes=[]; moving=[]; true_steps=[]
    for row,p in zip(dev,positions,strict=True):
        with np.load(root.parent/row["packed"]) as f:
            ticks=np.linspace(0,len(f["time_s"])-1,24).round().astype(int)
            truth=f["xyz"][ticks,20:22]
        errors.extend((100*np.linalg.norm(p-truth,axis=-1)).ravel())
        delta=np.broadcast_to(np.diff(truth,axis=0),np.diff(p,axis=2).shape)
        step=np.diff(p,axis=2)
        active=np.linalg.norm(delta,axis=-1)>.02
        changes.extend((100*np.linalg.norm(step-delta,axis=-1))[active])
        moving.extend((np.linalg.norm(step,axis=-1)>.02)[active])
        true_steps.extend(100*np.linalg.norm(delta,axis=-1)[active])
    e=np.asarray(errors)
    report["methods"][method]=dict(total=len(e),recovered=int(np.isfinite(e).sum()),
        median_cm=float(np.nanmedian(e)),p95_cm=float(np.nanpercentile(e,95)),
        within_5cm=float(np.mean(e<=5)),moving_intervals=len(changes),
        median_active_displacement_error_cm=float(np.nanmedian(changes)),
        stationary_predictor_active_displacement_error_cm=float(np.median(true_steps)),
        detected_motion_fraction=float(np.mean(moving)))
((folder.parent if dense else here)/"temporal-results.json").write_text(json.dumps(report,indent=2)+"\n")
print(report)
