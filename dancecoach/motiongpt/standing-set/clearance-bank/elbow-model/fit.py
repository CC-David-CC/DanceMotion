"""Fit the correction on the original training split and score reserved performances."""
import json
import numpy as np
from infer import here,bank,observations,predict,read

def target(folder,clip,tick,side):
    with np.load(folder/clip/"capture/mesh.npz") as f:
        return f["xyz"][tick,0,18+side]

inventory=read(bank/"inventory.json")
train=[r for r in inventory if r["split"]=="train" and not r["duplicate_of"]]
clips=[f"clearance-{r['seed']}" for r in train]
X=[];Y=[]
for clip,tick,side,elbow,x,basis,scale in observations(bank,clips):
    if x is not None:
        X.append(x)
        Y.append((target(bank,clip,tick,side)-elbow)@basis/scale)
X=np.array(X)
ridge=np.diag([0.,1.,1.,1.,1.,1.,1.])
weights=np.linalg.solve(X.T@X+ridge,X.T@Y)
np.savez(here/"weights.npz",weights=weights,train_source_hashes=[r["native_positions_sha256"] for r in train])
reserved=bank/"reserved-raises"
trials=[r for r in read(reserved/"results.json") if r["qualified"]]
assert not set(r["sha256"] for r in trials)&set(r["native_positions_sha256"] for r in train)
moving={f"reserved-{r['seed']}":int(r["side"]=="right") for r in trials}
rows=[]
for window in ("timing","descent"):
    folder=reserved/window
    rows.extend(dict(window=window,**r) for r in predict(folder,moving,weights,5))
(here/"frozen.json").write_text(json.dumps(rows))
for r in rows:
    actual=target(reserved/r["window"],r["clip"],r["tick"],r["side"])
    for k in ("raw","corrected"):
        r[k+"_error_m"]=None if r[k] is None else np.linalg.norm(actual-r[k])
summary=[]
for clip in moving:
    for active in (True,False):
        subset=[r for r in rows if r["clip"]==clip and (r["side"]==moving[clip])==active]
        for k in ("raw","corrected"):
            errors=[r[k+"_error_m"] for r in subset if r[k+"_error_m"] is not None]
            summary.append(dict(clip=clip,moving_arm=active,method=k,total=len(subset),estimated=len(errors),
                                within_10cm=sum(int(v<=.1) for v in errors),mean_error_m=float(np.mean(errors))))
(here/"scores.json").write_text(json.dumps(dict(train_clips=clips,train_examples=len(X),summary=summary,rows=rows),indent=2))
print(len(X),summary)
