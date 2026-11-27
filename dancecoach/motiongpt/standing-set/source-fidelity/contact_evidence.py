"""Compare decoded contact scores with the upstream joint-displacement feature definition."""
from pathlib import Path
import json
import numpy as np

here=Path(__file__).resolve().parent
root=here.parents[3]/"dancecoach/dataset/coverage-v1"
output=[]
for row in json.loads((root/"shards.json").read_text()):
    if row["split"]=="test" or row["build"]!="baseline":continue
    with np.load(root/"shards"/row["shard"]/"motion.npz") as data:
        pts=data["positions_y_up"][:,[7,10,8,11]]
        features=data["features"].reshape(-1,263)[:-1,-4:]
        decoder=features>=.5
        # Threshold used in upstream motion_process.py's 22-joint processing entry point.
        quiet=(np.diff(pts,axis=0)**2).sum(-1)<.002
        drift=[]
        for j in range(4):
            breaks=np.where(np.diff(np.r_[False,decoder[:,j],False]))[0].reshape(-1,2)
            for a,b in breaks:
                drift.append(float(np.linalg.norm(pts[a:b+1,j]-pts[a,j],axis=-1).max()*100))
        output.append(dict(skill=row["skill"],seed=row["seed"],samples=decoder.size,
            feature_active=int(decoder.sum()),velocity_quiet=int(quiet.sum()),agree=int((decoder==quiet).sum()),
            active_but_moving=int((decoder&~quiet).sum()),inactive_but_quiet=int((~decoder&quiet).sum()),
            max_travel_from_run_start_cm=max(drift,default=0)))
(here/"contact-evidence.json").write_text(json.dumps(output,indent=2)+"\n")
print(sum(r["agree"] for r in output), sum(r["samples"] for r in output),max(r["max_travel_from_run_start_cm"] for r in output))
