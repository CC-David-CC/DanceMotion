"""Place at most one additional reviewer selection on the first unlinked stereo pair."""
import hashlib
import json
from pathlib import Path

import numpy as np

here=Path(__file__).resolve().parent
orbit=here.parents[3]
root=orbit.parents[4]
links=json.loads((here/"wrist-links.json").read_text())
report=[]
for key,frames in links.items():
    take,room=key.split("/")
    # Record which samples descend from which anchor before assigning anatomical side.
    ancestry={}
    anchors=[]
    for f in frames:
        if "world" not in f:continue
        tick=f["tick"]
        if f.get("previous_tick") in ancestry:
            a,swap=ancestry[f["previous_tick"]]
            ancestry[tick]=(a,swap^f["flip"])
        elif len(anchors)<2:
            anchors.append(tick)
            ancestry[tick]=(tick,0)
    rig=json.loads((orbit/take/"cameras.json").read_text())
    path=root/rig["trial"]/"motion.npz"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==rig["motion_sha256"]
    with np.load(path) as motion:
        truth=motion["positions_y_up"][:,[20,21]][:,:,[0,2,1]]*[1,-1,1]
    by_tick={f["tick"]:f for f in frames}
    visits=[]
    for a in anchors:
        # Simulated reviewer identifies the nearer wrist at this anchor only.
        side=int(np.linalg.norm(np.asarray(by_tick[a]["world"])-truth[a,1],axis=1).argmin())
        later=[]
        for tick,(parent,swap) in ancestry.items():
            if parent!=a or tick==a:continue
            pos=np.asarray(by_tick[tick]["world"][side^swap])
            left,right=np.linalg.norm(truth[tick]-pos,axis=1)
            later.append(dict(tick=tick,right_cm=float(100*right),closer_to_right=bool(right<left)))
        visits.append(dict(anchor_tick=a,selection="AB"[side],later=later))
    report.append(dict(take=take,room=room,instants=len(frames),visits=visits))
output=dict(method="One ideal reviewer selection on the first supported pair and, if available, the first subsequent pair without a named predecessor. 5 Hz detector links only. Exclude both manual selections from propagated measurements. Room appearances share performances.",rows=report)
(root/"site/10/wrist-track/correction/second-selection.json").write_text(json.dumps(output,indent=2)+"\n")
for i in (0,1):
    visits=[r["visits"][i] for r in report if len(r["visits"])>i]
    results=[s for v in visits for s in v["later"]]
    print(i+1,len(visits),len(results),sum(s["right_cm"]<=10 for s in results),sum(s["closer_to_right"] for s in results))
print(report[-1])
