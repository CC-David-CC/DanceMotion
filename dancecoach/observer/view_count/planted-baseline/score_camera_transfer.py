"""Compare the same wave in the same rooms with two different camera rigs."""
import hashlib
import json
from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent
root=here.parents[2]/"dataset/planted-capture"
out=here/"camera-transfer"
cells=[]
for rig,folder in (("original","right-wave-261128184"),("orbits","orbit-test-wave-184")):
    pred=out/rig/"recovered.npz"
    assert hashlib.sha256(pred.read_bytes()).hexdigest()==(pred.parent/"SHA256SUMS").read_text().split()[0]
    with np.load(root/folder/"training.npz") as data, np.load(pred) as result:
        for key in ("time_s","group","rooms","cameras"):
            np.testing.assert_array_equal(result[key],data[key])
        xyz=data["xyz"]
        if rig=="original":
            reference=xyz
            group=data["group"].item()
        else:
            np.testing.assert_array_equal(reference,xyz)
            assert group==data["group"].item()
        for views,est in zip(result["subsets"],result["world_m"],strict=True):
            e=np.linalg.norm(est-xyz,axis=-1)*100
            cells.append(dict(rig=rig,views=views.split("+"),
                              joints_cm=float(e[...,[i for i in range(22) if i not in (13,14)]].mean()),
                              wrists_cm=float(e[...,20:22].mean()),right_wrist_cm=float(e[...,21].mean()),
                              right_wrist_p95_cm=float(np.percentile(e[...,21],95))))
summary=[]
for rig in ("original","orbits"):
    for n in (1,2,4):
        rows=[r for r in cells if r["rig"]==rig and len(r["views"])==n]
        summary.append(dict(rig=rig,views=n,**{k:float(np.mean([r[k] for r in rows]))
                       for k in ("joints_cm","wrists_cm","right_wrist_cm","right_wrist_p95_cm")}))
(out/"scores.json").write_text(json.dumps(dict(source_group=group,summary=summary,cells=cells),indent=2)+"\n")
print(json.dumps(summary,indent=2))
