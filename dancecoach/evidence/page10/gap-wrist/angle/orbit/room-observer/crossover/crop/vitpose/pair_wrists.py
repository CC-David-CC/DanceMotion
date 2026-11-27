"""Match wrist sets across views without assuming either camera knows anatomical side."""
import itertools
import json
from pathlib import Path
import sys
import numpy as np
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from score import geometry, projection, root
orbit = here.parents[3]
groups = {}
for row in json.loads((here/"detections.json").read_text())["rows"]:
    if row["supplied"]:
        key = row["take"],row["appearance"],row["tick"]
        groups.setdefault(key,{})[row["view"]] = np.asarray(row["supplied"][0]["keypoints"])[[9,10]]
decisions = []
for (take,room,tick),views in sorted(groups.items()):
    if len(views)!=2: continue
    rig = json.loads((orbit/take/"cameras.json").read_text())
    cams = [projection(rig["views"][view],tick) for view in ("front","oblique")]
    candidates = []
    for order in [(0,1),(1,0)]:
        matches = [geometry(cams,np.array([views["front"][i],views["oblique"][j]]),2) for i,j in enumerate(order)]
        if all(matches):
            candidates.append((max(g[1] for g in matches),order,[g[0] for g in matches]))
    if candidates:
        residual,order,world = min(candidates)
        decisions.append(dict(take=take,room=room,tick=tick,order=order,residual_px=residual,world=world))
frozen = here/"unlabeled-pairs.json"
frozen.write_text(json.dumps(decisions)+"\n")
results = []
for d in json.loads(frozen.read_text()):
    rig = json.loads((orbit/d["take"]/"cameras.json").read_text())
    with np.load(root/rig["trial"]/"motion.npz") as m:
        reference = m["positions_y_up"][d["tick"],20:22][:,[0,2,1]]*[1,-1,1]
    costs = [100*np.linalg.norm(d["world"]-reference[list(order)],axis=1).max() for order in itertools.permutations(range(2))]
    results.append(dict(**d,both_error_unordered_cm=float(min(costs)),both_error_front_labeled_cm=float(costs[0])))
summary = []
for take in ("right912small","wave914small"):
    for room in ("tile","wood","speckled"):
        rows = [r for r in results if (r["take"],r["room"])==(take,room)]
        summary.append(dict(take=take,room=room,reported=len(rows),both_within_10cm=sum(r["both_error_unordered_cm"]<=10 for r in rows),
                            both_correctly_named_within_10cm=sum(r["both_error_front_labeled_cm"]<=10 for r in rows)))
print(summary)
(root/"site/10/wrist-track/unlabeled-pairs.json").write_text(json.dumps(dict(method="Choose positive-depth wrist pairing minimizing worst two-view reprojection error. Score both wrists within 10 cm, allowing a global left/right swap only for the unordered metric. Front-labeled metric trusts the front camera's anatomical labels.",summary=summary,rows=results),indent=2)+"\n")
