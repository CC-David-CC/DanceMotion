"""Compare sagittal foot marker choices without editing any captured rig or target."""
from pathlib import Path
import json
import sys
import mujoco as mj
import numpy as np

here=Path(__file__).resolve().parent
motion=here.parents[1]
sys.path.insert(0,str(motion))
from world_reference import reference
from leg_feasibility import planar_leg_bound_cm

dataset=motion.parents[1]/"dancecoach/dataset/coverage-v1"
rows=[]
for r in json.loads((dataset/"shards.json").read_text()):
    if r["split"]=="test":continue
    folder=dataset/"shards"/r["shard"]
    model=mj.MjModel.from_xml_path(str(folder/"actuated_model.xml"))
    rest=mj.MjData(model)
    mj.mj_kinematics(model,rest)
    with np.load(folder/"motion.npz") as f:
        source=f["positions_y_up"]
    _,target=reference(model,source,json.loads((folder/"generation.json").read_text())["fps"])
    lengths={}
    for marker in ("toe","mtp","forefoot","source_scaled"):
        adjusted=target.copy()
        marker_lengths=[]
        for side,offset in (("left",0),("right",1)):
            def point(name):
                return rest.xpos[model.body(f"body_{side}_{name}").id]
            distal=10+offset
            ankle=7+offset
            knee=4+offset
            norm=lambda v:np.linalg.norm(v,axis=-1)
            if marker=="source_scaled":
                ratio=norm(source[:,distal]-source[:,ankle])/norm(source[:,ankle]-source[:,knee])
                distance=float(np.median(ratio))*norm(point("ankle")-point("knee"))
            else:
                distance=norm(point(marker)-point("ankle"))
            marker_lengths.append(float(distance*100))
            ray=target[:,distal]-target[:,ankle]
            adjusted[:,distal]=target[:,ankle]+distance*ray/norm(ray)[:,None]
        bounds=planar_leg_bound_cm(model,adjusted)
        lengths[marker]=dict(ankle_distance_cm=marker_lengths,peak_bound_cm=float(bounds.max()),
                             ruled_out=int((bounds>=1).sum()),keyframes=len(bounds))
    rows.append(dict(skill=r["skill"],build=r["build"],seed=r["seed"],split=r["split"],markers=lengths))
(here/"foot-marker.json").write_text(json.dumps(rows,indent=2)+"\n")
for marker in rows[0]["markers"]:
    v=[r["markers"][marker] for r in rows]
    print(marker,sum(x["ruled_out"]>0 for x in v), np.round([min(x["ankle_distance_cm"][0] for x in v),max(x["ankle_distance_cm"][0] for x in v)],2),
          round(max(x["peak_bound_cm"] for x in v),2))
