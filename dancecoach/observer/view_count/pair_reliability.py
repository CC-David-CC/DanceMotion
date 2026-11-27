"""Evaluate whether two delayed views support a wrist estimate within 5 cm."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from asynchronous_stereo import HERE, MODEL, OUT, arrivals, observations, rays, readout

DEST = OUT/"reliability"
LIMIT_M = .05
TARGET_PRECISION = .9
FEATURES = ("ray_angle_sine", "closest_ray_gap_m", "depth_point_gap_m", "older_age_frames",
            "age_difference_frames", "recent_wrist_speed_m_per_tick")


def stream(origin, direction, ranges, rows, gain):
    t,a,b,start,end = rows.T
    base,delta,_ = observations(origin,direction,ranges,rows)
    pose = base+gain*delta
    cross = np.cross(direction[a,0],direction[b,1])
    sine = np.linalg.norm(cross,axis=1)
    gap = abs(np.sum((origin[a,0]-origin[b,1])*cross,axis=1))/np.maximum(sine,1e-8)
    p = origin[a,0]+direction[a,0]*ranges[a,0,None]
    q = origin[b,1]+direction[b,1]*ranges[b,1,None]
    speed = np.r_[0.,np.linalg.norm(np.diff(pose,axis=0),axis=1)/np.diff(t)]
    features = np.column_stack((sine,gap,np.linalg.norm(p-q,axis=1),t-np.minimum(a,b),abs(a-b),speed))
    return pose,features


def examples(side, train, gain):
    archive = (MODEL/f"train-{side}.npz" if train else HERE/"held-out.npz" if side=="right"
               else HERE.parents[1]/"dataset/prompt-studio/left-test-461/eight/packed.npz")
    pixels = MODEL/(("train-" if train else "")+side+"-pixels.npy")
    depth_dir = HERE/"projected-depth"
    depths = np.load(depth_dir/f"train-{side}-depth.npy") if train else np.load(depth_dir/f"{side}-camera.npy")[...,2]
    with np.load(archive) as f:
        cameras = f["cameras"].tolist()
    for pair in combinations(cameras,2):
        group,o,d,r = rays(archive,pixels,side,pair,depths)
        for room in range(len(o)):
            seed = 261129+2*int(side=="right")+room
            rows = readout(arrivals(np.arange(o.shape[1]),"jitter",np.random.default_rng(seed)))
            pose,x = stream(o[room],d[room],r[room],rows,gain)
            yield group,pair,room,rows[:,0],pose,x,archive


def errors(archive,side,t,pose):
    with np.load(archive) as f:
        target = f["xyz"][t,20 if side=="left" else 21]
    return np.linalg.norm(target-pose,axis=-1)


def summary(error,accepted):
    e=error[accepted]
    return dict(total=len(error),accepted=len(e),within_5cm=int((e<=LIMIT_M).sum()),
                coverage=float(accepted.mean()),precision=float((e<=LIMIT_M).mean()) if len(e) else None,
                all_mean_cm=float(error.mean()*100),accepted_mean_cm=float(e.mean()*100) if len(e) else None)


def run():
    DEST.mkdir(exist_ok=True)
    timing=json.loads((OUT/"depth-prior/timing-model.json").read_text())
    groups=timing["training_groups"]
    gain=timing["gain"]
    sets=[[],[]]
    for side in ("left","right"):
        for group,pair,room,t,pose,x,archive in examples(side,True,gain):
            assert group in groups
            sets[room].append((x,errors(archive,side,t,pose),side))
    x=np.concatenate([row[0] for row in sets[0]])
    y=np.concatenate([row[1] for row in sets[0]])<=LIMIT_M
    mean=x.mean(0)
    scale=np.maximum(x.std(0),1e-8)
    def design(x):
        z=(x-mean)/scale
        return np.column_stack((np.ones(len(x)),z))
    design_x=design(x)
    def objective(beta):
        logit=design_x@beta
        loss=np.logaddexp(0,logit).sum()-y.astype(float)@logit
        return loss+.5*sum(beta[1:]**2),design_x.T@(expit(logit)-y)+np.r_[0.,beta[1:]]
    opt=minimize(objective,np.zeros(design_x.shape[1]),jac=True,method="L-BFGS-B")
    if not opt.success:
        raise RuntimeError(opt.message)
    def predict(x):
        return expit(design(x)@opt.x)
    cal={}
    for side in ("left","right"):
        rows=[row for row in sets[1] if row[2]==side]
        cal[side]=(predict(np.concatenate([row[0] for row in rows])),np.concatenate([row[1] for row in rows]))
    # Lowest threshold on the training rehearsal room with sufficient coverage and precision on each arm.
    threshold=None
    for level in np.linspace(.05,.99,95):
        scores=[summary(err,prob>=level) for prob,err in cal.values()]
        if all(s["accepted"]>=100 and s["precision"]>=TARGET_PRECISION for s in scores):
            threshold=float(level)
            break
    rank_cutoff=float(np.quantile(np.concatenate([p for p,e in cal.values()]),.9))
    model=dict(features=FEATURES,beta=opt.x.tolist(),mean=mean.tolist(),scale=scale.tolist(),
               training_groups=groups,target_precision=TARGET_PRECISION,threshold=threshold,
               diagnostic_top_decile_cutoff=rank_cutoff,
               calibration={side:summary(e,p>=rank_cutoff) for side,(p,e) in cal.items()})
    (DEST/"model.json").write_text(json.dumps(model,indent=2))
    frozen={}
    evaluate=[]
    for side in ("left","right"):
        for group,pair,room,t,pose,x,archive in examples(side,False,gain):
            assert group not in groups
            key="-".join((side,*pair,str(room)))
            frozen[key]=predict(x)
            evaluate.append((key,side,pair,t,pose,archive))
    np.savez_compressed(DEST/"confidence.npz",**frozen)
    grouped={}
    for key,side,pair,t,pose,archive in evaluate:
        grouped.setdefault("-".join((side,*pair)),[]).append((frozen[key],errors(archive,side,t,pose)))
    report={}
    for key,rows in grouped.items():
        p,e=map(np.concatenate,zip(*rows))
        report[key]=dict(all=summary(e,np.ones(len(e),bool)),
                         diagnostic=summary(e,p>=rank_cutoff),
                         qualified=summary(e,p>=threshold if threshold is not None else np.zeros(len(e),bool)))
    (DEST/"scores.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    run()
