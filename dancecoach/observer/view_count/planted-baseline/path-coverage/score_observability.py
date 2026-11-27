"""Stratify two-view right-wrist errors by first surface hit along the wrist ray."""
from pathlib import Path
import json
import numpy as np

here=Path(__file__).resolve().parent
root=here.parents[3]/"dataset/planted-capture"
rows=[]
for mode,folder in (("original","right-wave-261128184"),("orbit","orbit-test-wave-184"),("fresh","paths-991-right-wave-261128184")):
    with np.load(root/folder/"training.npz") as f:
        xyz=f["xyz"][:,21]
        rooms=f["rooms"]; cams=f["cameras"].tolist()
    flags=[]
    for room in rooms:
        with np.load(root/folder/room/"joint-view-labels.npz") as q:
            np.testing.assert_array_equal(q["cameras"],cams)
            flags.append(q["first_surface_class"][:,:,21]==2)
    flags=np.stack(flags)
    for model in ("baseline","expanded"):
        run=here/f"{mode}-{model}"
        if model=="baseline" and mode!="fresh":run=here.parent/"camera-transfer"/("original" if mode=="original" else "orbits")
        values={k:[] for k in range(3)}
        with np.load(run/"recovered.npz") as pred:
            for name,pose in zip(pred["subsets"],pred["world_m"],strict=True):
                views=name.split("+")
                if len(views)!=2:continue
                hits=flags[:,:,[cams.index(v) for v in views]].sum(-1)
                err=np.linalg.norm(pose[:,:,21]-xyz,axis=-1)*100
                for k in values:values[k].append(err[hits==k])
        for k,parts in values.items():
            vals=np.concatenate(parts)
            rows.append(dict(camera_test=mode,model=model,person_first_views=k,samples=len(vals),
                             right_wrist_cm=float(vals.mean()) if len(vals) else None))
(here/"observability.json").write_text(json.dumps(rows,indent=2)+"\n")
print([r for r in rows if r["camera_test"]=="fresh"])
