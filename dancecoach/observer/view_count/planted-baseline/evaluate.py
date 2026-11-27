"""Score frozen per-image estimates against withheld MuJoCo joint positions."""
import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from score import fuse

root=here.parents[2]/"dataset/planted-capture"
rows=json.loads((root/"dataset.json").read_text())["rows"]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--heatmap",action="store_true")
parser.add_argument("--arm-fit",action="store_true")
args=parser.parse_args()
heatmap=args.heatmap or args.arm_fit
manifests=[here/"frozen/SHA256SUMS"]
if heatmap:
    manifests.append(here/"heatmaps/SHA256SUMS")
for line in [line for path in manifests for line in path.read_text().splitlines()]:
    digest,file=line.split()
    if hashlib.sha256((here/file).read_bytes()).hexdigest()!=digest:
        raise ValueError(file)
# Slots 13 and 14 repeat the shoulders. Each physical landmark contributes once.
slots=[i for i in range(22) if i not in (13,14)]
with np.load(here/"train.npz") as train:
    mean_pose=train["xyz"].mean(0)
    skeleton=train["xyz"]
    lengths=np.stack([np.linalg.norm(skeleton[:,j+2:j+4]-skeleton[:,j:j+2],axis=-1).mean(0) for j in (16,18)])
    groups=set(train["group"].tolist())

def errors(estimate,truth):
    distance=np.linalg.norm(estimate-truth,axis=-1)*100
    return dict(joints_cm=float(distance[...,slots].mean()),
                wrists_cm=float(distance[...,20:22].mean()),
                wrist_p95_cm=float(np.percentile(distance[...,20:22],95)))

results=[]
for row in rows:
    if row["split"]!="held_out":continue
    with np.load(root/row["packed"]) as fixture:
        group=str(fixture["group"])
        assert group==row["group"] and group not in groups
        truth=fixture["xyz"][None]
        cv=fixture["cv"]
        names=fixture["cameras"].tolist()
        for branch in ((4,) if heatmap else (2,4)):
            pred=np.load(here/"frozen"/group/f"predicted-camera-{branch}.npy")
            assert pred.shape==(*cv.shape[:3],22,3) and np.isfinite(pred).all()
            if heatmap:
                uv=np.load(here/"heatmaps"/group/"pixels.npy")
                assert uv.shape==(*cv.shape[:3],22,2) and np.isfinite(uv).all()
                k=fixture["K"]
                uv1=np.concatenate((uv,np.ones_like(uv[...,:1])),axis=-1)
                rays=np.linalg.solve(k[...,None,:,:],uv1[...,None])[...,0]
                pred[...,:2]=rays[...,:2]/rays[...,2:]
            for n in (4,2,1):
                for views in combinations(range(4),n):
                    if args.arm_fit:
                        from arm_fusion import recover
                        estimate=recover(pred[:,:,views],cv[:,:,views],lengths)
                    else:
                        estimate=fuse(pred[:,:,views],cv[:,:,views])
                    results.append(dict(take=row["take"],branch=branch,views=[names[i] for i in views],
                                        **errors(estimate,truth)))
        results.append(dict(take=row["take"],branch=0,views=[],**errors(mean_pose,truth)))
summary=[]
for branch,n in sorted({(r["branch"],len(r["views"])) for r in results}):
    cells=[r for r in results if r["branch"]==branch and len(r["views"])==n]
    summary.append(dict(training_views=branch,inference_views=n,**{k:float(np.mean([r[k] for r in cells]))
                     for k in ("joints_cm","wrists_cm","wrist_p95_cm")}))
(here/("arm-fit-scores.json" if args.arm_fit else "heatmap-scores.json" if heatmap else "scores.json")).write_text(json.dumps(dict(summary=summary,cells=results),indent=2)+"\n")
print(json.dumps(summary,indent=2))
