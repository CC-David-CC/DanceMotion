"""Score a fixed wrist-height gate on separate original and shifted camera layouts."""
import json
import numpy as np
from infer import here,bank,predict,read

reserved=bank/"reserved-raises"
clips={f"reserved-{r['seed']}":int(r["side"]=="right") for r in read(reserved/"results.json") if r["qualified"]}
# These original validation and test motions were excluded from fitting the correction.
# Use the measured side for the mislabeled left-arm request.
sets=[("validation",bank,{"clearance-2611252105":0},0),
      ("original-test",bank,{"clearance-2611252107":1},0),
      ("original-layout",reserved/"original-rig",clips,0),("shifted-layout",reserved,clips,0),
      ("rise",reserved/"timing",clips,5),("descent",reserved/"descent",clips,5)]
weights=np.load(here/"weights.npz")
inventory=read(bank/"inventory.json")
trained=set(weights["train_source_hashes"])
assert all(r["native_positions_sha256"] not in trained for r in inventory if f"clearance-{r['seed']}" in {k for _,_,c,_ in sets for k in c})
assert all(r["sha256"] not in trained for r in read(reserved/"results.json") if r["qualified"])
rows=[]
for name,folder,arms,first in sets:
    for r in predict(folder,arms,weights["weights"],first,True):
        rows.append(dict(dataset=name,**r))
(here/"wrist-gate-frozen.json").write_text(json.dumps(rows))
summary=[]
for name,folder,arms,first in sets:
    for clip,side in arms.items():
        with np.load(folder/clip/"capture/mesh.npz") as f:
            world=f["xyz"][:,0]
        for active in (True,False):
            part=[r for r in rows if r["dataset"]==name and r["clip"]==clip and (r["side"]==side)==active]
            out=dict(dataset=name,clip=clip,performing_arm=active,count=len(part),applied=sum(r["applied"] for r in part))
            for method in ("raw","corrected"):
                errors=[np.linalg.norm(world[r["tick"],18+r["side"]]-r[method]) for r in part if r[method] is not None]
                out[method]=dict(estimated=len(errors),within_10cm=sum(int(e<=.1) for e in errors),mean_m=np.mean(errors))
            summary.append(out)
(here/"wrist-gate-scores.json").write_text(json.dumps(summary,indent=2))
for r in summary:print(r['dataset'],r['clip'],r['performing_arm'],r['applied'],r['raw']['within_10cm'],r['corrected']['within_10cm'],r['corrected']['estimated'])
