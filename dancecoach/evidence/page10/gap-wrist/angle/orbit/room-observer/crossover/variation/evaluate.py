"""Apply the preregistered screen to two model pairs on exactly the same samples."""
import hashlib
import json
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from score import score,root,projection
import numpy as np

families = {}
for name,folder in [("previous",here/"baseline"),("varied",here)]:
    rows = score(folder,("tile","wood","speckled"),verify_original=name=="previous")
    for row in rows:
        row["passes"] = (row["paired"]>=.25*row["sampled"] and row["within_10cm"]>=.9*row["paired"])
        take = row["take"]
        rig = json.loads((here.parents[2]/take/"cameras.json").read_text())
        with np.load(root/rig["trial"]/"motion.npz") as motion:
            wrist = motion["positions_y_up"][::10,21][:,[0,2,1]]*[1,-1,1]
        row["median_wrist_error_px_before_agreement"] = {}
        for v,view in enumerate(("front","oblique")):
            target = []
            for i,w in enumerate(wrist):
                q = projection(rig["views"][view],10*i) @ np.r_[w,1]
                target.append(q[:2]/q[2])
            by_model = {}
            for branch in ("mixed","mirrored"):
                with np.load(folder/branch/f"pred-{take}-{row['room']}.npz") as d:
                    err = np.linalg.norm(d["xy"][v,:,5]-target,axis=-1)
                by_model[branch] = float(np.median(err))
            row["median_wrist_error_px_before_agreement"][view] = by_model
        print(name,row["take"],row["room"],row["within_10cm"],row["paired"],row["sampled"],row["passes"])
    families[name] = rows
runs = []
for branch in ("mixed","mirrored"):
    run = json.loads((here/branch/"run.json").read_text())
    assert run["weights_sha256"] == hashlib.sha256((here/branch/"arm-heatmaps.pt").read_bytes()).hexdigest()
    assert run["training_sha256"] == hashlib.sha256((here/"training.npz").read_bytes()).hexdigest()
    runs.append(run)
report = dict(protocol=json.loads((here/"protocol.json").read_text()),runs=runs,results=families)
(root/"site/10/wrist-track/room-variation.json").write_text(json.dumps(report,indent=2)+"\n")
