"""Evaluate detector score and stereo consistency before reporting an elbow position."""
import json
from pathlib import Path
import sys
import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[3]/"ensemble-pilot"))
from triangulation import triangulate

def read(path):
    return json.loads(path.read_text())

# Experimental reporting limits on synchronized 640x480 images.
minimum_score = 0.8
maximum_residual_px = 3.0
large_error_m = 0.10
policies = ("available","confidence","geometry","both","both_with_lengths")
frozen = []
for window in ("timing","descent"):
    folder = here.parent/window
    images = read(folder/"images.json")
    native = read(folder/"vitpose-native.json")
    observations = {(images[r["case"]]["clip"], images[r["case"]]["view"], images[r["case"]]["tick"]):r["poses"]
                    for r in native["rows"]}
    for clip in sorted({m["clip"] for m in images.values()}):
        shots = read(folder/clip/"capture/scene.json")["shots"]
        matrices = {(s["view"],s["tick"]):np.array(s["K"])@np.array(s["world_to_camera_cv"])[:3] for s in shots}
        for shot in shots:
            tick = shot["tick"]
            if shot["view"]!="front" or tick<5:
                continue
            lengths = []
            for offset in (0,1):
                arm = []
                for j in (5+offset,7+offset,9+offset):
                    pair=[]
                    for view in ("front","orbit"):
                        people=observations[clip,view,tick]
                        if len(people)==1 and people[0]["scores"][j]>=0.2:
                            pair.append((matrices[view,tick],people[0]["points"][j]))
                    point=triangulate(pair) if len(pair)==2 else None
                    if point is not None:
                        arm.append(point)
                if len(arm)==3:
                    lengths.append(np.linalg.norm(np.diff(arm,axis=0),axis=1))
            symmetry=None
            if len(lengths)==2 and np.min(lengths)>0:
                symmetry=float(np.min(np.min(lengths,axis=0)/np.max(lengths,axis=0)))
            for side,joint in (("left",7),("right",8)):
                pair = []
                scores = []
                for view in ("front","orbit"):
                    poses = observations[clip,view,tick]
                    if len(poses)==1:
                        scores.append(poses[0]["scores"][joint])
                        pair.append((matrices[view,tick],poses[0]["points"][joint]))
                point = triangulate(pair) if len(pair)==2 and min(scores)>=0.2 else None
                residual = None
                if point is not None:
                    distances = []
                    for matrix,pixel in pair:
                        p = matrix@np.r_[point,1.]
                        distances.append(np.linalg.norm(p[:2]/p[2]-pixel))
                    residual = max(distances)
                available = point is not None
                confidence = available and min(scores)>=minimum_score
                geometry = available and residual<=maximum_residual_px
                frozen.append(dict(window=window,clip=clip,tick=tick,source_tick=shot["source_tick"],side=side,
                                   bilateral_length_agreement=symmetry,scores=scores,max_residual_px=residual,world_m=point.tolist() if available else None,
                                   use=dict(available=available,confidence=confidence,geometry=bool(geometry),
                                            both=bool(confidence and geometry),
                                            both_with_lengths=bool(confidence and geometry and symmetry is not None and symmetry>=0.8))))
(here/"elbow-reliability-frozen.json").write_text(json.dumps(frozen))

moving = {f"reserved-{r['seed']}":r["side"] for r in read(here.parent/"results.json") if r["qualified"]}
truth = {}
for row in frozen:
    key = row["window"],row["clip"]
    if key not in truth:
        with np.load(here.parent/key[0]/key[1]/"capture/mesh.npz") as mesh:
            truth[key] = mesh["xyz"][:,0]
    actual = truth[key][row["tick"],18+int(row["side"]=="right")]
    row["error_m"] = None if row["world_m"] is None else np.linalg.norm(actual-row["world_m"])
    row["moving"] = moving[row["clip"]]==row["side"]
summary = []
for active in (True,False):
    for policy in policies:
        subset = [r for r in frozen if r["moving"]==active]
        errors = [r["error_m"] for r in subset if r["use"][policy]]
        summary.append(dict(moving=active,policy=policy,total=len(subset),reported=len(errors),
                            over_10cm=sum(int(e>large_error_m) for e in errors),
                            mean_error_m=float(np.mean(errors)) if errors else None))
print(json.dumps(summary,indent=2))
(here/"elbow-reliability-scores.json").write_text(json.dumps(dict(minimum_score=minimum_score,
    maximum_residual_px=maximum_residual_px,large_error_m=large_error_m,summary=summary,rows=frozen),indent=2))
