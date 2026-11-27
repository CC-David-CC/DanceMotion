"""Causal two-camera wrist fusion with transport delays and lost frames at the observer."""
from pathlib import Path
import json
import argparse
import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE/"asynchronous-stereo"
MODEL=HERE/"orbit-heatmap"


def arrivals(ticks, mode, rng):
    n=len(ticks)
    delay=np.zeros((n,2),int)
    lost=np.zeros_like(delay,bool)
    if mode=="jitter":
        delay[:,0]=rng.integers(0,5,n)
        delay[:,1]=rng.integers(1,5,n)
    elif mode:
        delay[:,1]=int(mode)
    if mode:
        lost=rng.random((n,2))<.02
    return np.where(lost,n+1,ticks[:,None]+delay)


def readout(arrival):
    n=len(arrival)
    exposure=np.arange(n)
    rows=[]
    for t in exposure:
        visible=arrival<=t
        latest=np.where(visible,exposure[:,None],-1).max(axis=0)
        if latest.min()<0:
            continue
        common=exposure[visible.all(axis=1)]
        end=start=-1
        if len(common):
            end=common[-1]
            older=common[common<=end-5]
            if len(older) and end-older[-1]<=10 and t-end<=10:
                start=older[-1]
        rows.append((t,*latest,start,end))
    return np.asarray(rows,dtype=int)


def rays(archive,pixel_file,side,pair,depths):
    with np.load(archive) as f:
        indices=[f["cameras"].tolist().index(c) for c in pair]
        cv=f["cv"][:,:,indices]
        k=f["K"][:,:,indices]
        group=str(f["group"])
        np.testing.assert_allclose(np.diff(f["time_s"]),.02,atol=1e-7)
    wrist=20 if side=="left" else 21
    pixels=np.load(pixel_file)[:,:,indices,wrist]
    uv=np.concatenate((pixels,np.ones_like(pixels[...,:1])),axis=-1)
    normalized=np.linalg.solve(k,uv[...,None])[...,0]
    rot=cv[...,:3]
    origin=-np.einsum("...ab,...a->...b",rot,cv[...,3])
    direction=np.einsum("...ab,...a->...b",rot,normalized)
    length=np.linalg.norm(direction,axis=-1)
    ranges=None if depths is None else depths[:,:,indices,wrist]*length
    return group,origin,direction/length[...,None],ranges


def meet(origin,direction,ranges):
    # Midpoint of the closest points on the two observed rays.
    outer=direction[...,None]*direction[...,None,:]
    weights=np.eye(3)-outer
    if ranges is not None:
        weights+=.05*outer
        origin=origin+ranges[...,None]*direction
    rhs=(weights@origin[...,None]).sum(axis=-3)
    point=np.linalg.solve(weights.sum(axis=-3),rhs)[...,0]
    return point


def observations(origin,direction,ranges,rows):
    t,a,b,start,end=rows.T
    sync=meet(origin,direction,ranges)
    o=np.stack((origin[a,0],origin[b,1]),axis=1)
    d=np.stack((direction[a,0],direction[b,1]),axis=1)
    exposure_range=None if ranges is None else np.stack((ranges[a,0],ranges[b,1]),axis=1)
    baseline=meet(o,d,exposure_range)
    vel=np.zeros_like(baseline)
    usable=(start>=0)
    vel[usable]=(sync[end[usable]]-sync[start[usable]])/(end[usable]-start[usable])[:,None]
    # Bound the effect of contradictory rays on the causal wrist-velocity estimate.
    vel*=np.minimum(1.,.08/np.maximum(1e-9,np.linalg.norm(vel,axis=-1)))[:,None]
    age=t[:,None]-np.stack((a,b),axis=1)
    corrected=meet(o+age[:,:,None]*vel[:,None],d,exposure_range)
    return baseline,corrected-baseline,sync[t]


def run(use_depth):
    output=OUT/"depth-prior" if use_depth else OUT
    output.mkdir(exist_ok=True,parents=True)
    numer=denom=0.
    groups=set()
    training_rows=0
    for i,side in enumerate(("left","right")):
        file=MODEL/f"train-{side}.npz"
        depths=np.load(HERE/"projected-depth"/f"train-{side}-depth.npy") if use_depth else None
        # Fit on both rooms and multiple fixed/moving pair layouts.
        for pair in (("Fixed","Moving"),("TrainingOrbit1","TrainingOrbit2"),("Side","TrainingOrbit4")):
            group,origin,direction,ranges=rays(file,MODEL/f"train-{side}-pixels.npy",side,pair,depths)
            groups.add(group)
            for room in range(len(origin)):
                for seed in range(5):
                    arrival=arrivals(np.arange(origin.shape[1]),"jitter",np.random.default_rng(100*i+10*room+seed))
                    rows=readout(arrival)
                    base,delta,sync=observations(origin[room],direction[room],None if ranges is None else ranges[room],rows)
                    # Isolate the effect of late data by predicting the synchronized estimator output.
                    numer+=np.sum((sync-base)*delta)
                    denom+=np.sum(delta*delta)
                    training_rows+=len(rows)
    gain=float(np.clip(numer/denom,0,1))
    assert len(groups)==2
    (output/"timing-model.json").write_text(json.dumps(dict(gain=gain,training_groups=sorted(groups),
                                                        training_rows=training_rows),indent=2))
    report={}
    saved={}
    for i,side in enumerate(("left","right")):
        archive=HERE/"held-out.npz" if side=="right" else HERE.parents[1]/"dataset/prompt-studio/left-test-461/eight/packed.npz"
        depths=np.load(HERE/"projected-depth"/f"{side}-camera.npy")[...,2] if use_depth else None
        pairs=[("Fixed","Moving")]
        if side=="left":
            pairs += [("Fixed","WideOrbit"),("LowDolly","Handheld")]
        for pair in pairs:
            group,origin,direction,ranges=rays(archive,MODEL/f"{side}-pixels.npy",side,pair,depths)
            assert group not in groups
            label=side+"-"+"-".join(pair)
            report[label]={}
            for mode in (0,1,2,3,4,"jitter"):
                records=[]
                for room in range(len(origin)):
                    arrival=arrivals(np.arange(origin.shape[1]),mode,np.random.default_rng(261129+i*2+room))
                    rows=readout(arrival)
                    base,delta,sync=observations(origin[room],direction[room],None if ranges is None else ranges[room],rows)
                    prefix=f"{label}-{mode}-{room}"
                    pred=base+gain*delta
                    saved.update({prefix+"-arrivals":arrival,prefix+"-indices":rows,prefix+"-xyz":pred})
                    records.append((rows[:,0],base,pred,sync))
                # Predictions are formed using only RGB rays, exposure-time calibration and availability.
                with np.load(archive) as f:
                    truth=f["xyz"][:,20 if side=="left" else 21]
                ticks,base,pred,sync=map(np.concatenate,zip(*records))
                target=truth[ticks]
                dist=lambda a,b:100*np.linalg.norm(a-b,axis=-1)
                report[label][str(mode)]=dict(frames=len(ticks),possible=2*len(truth),
                    sync_cm=float(dist(sync,target).mean()),stale_cm=float(dist(base,target).mean()),
                    corrected_cm=float(dist(pred,target).mean()),corrected_p95_cm=float(np.percentile(dist(pred,target),95)),
                    stale_shift_cm=float(dist(base,sync).mean()),corrected_shift_cm=float(dist(pred,sync).mean()))
                if not mode:
                    np.testing.assert_allclose(pred,sync,atol=1e-8)
    np.savez_compressed(output/"readouts.npz",**saved)
    (output/"scores.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth-prior",action="store_true")
    run(parser.parse_args().depth_prior)
