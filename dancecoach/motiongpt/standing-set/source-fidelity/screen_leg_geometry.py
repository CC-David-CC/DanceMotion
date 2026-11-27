"""Evaluate the necessary coplanarity condition on all training/development matrix sources."""
from pathlib import Path
import json
import sys
import mujoco as mj
import numpy as np

here=Path(__file__).resolve().parent
motion=here.parents[1]
sys.path.insert(0,str(motion))
from leg_feasibility import planar_leg_bound_cm
from world_reference import reference

dataset=motion.parents[1]/"dancecoach/dataset/coverage-v1"
summary=[]
for row in json.loads((dataset/"shards.json").read_text()):
    if row["split"]=="test":continue
    folder=dataset/"shards"/row["shard"]
    model=mj.MjModel.from_xml_path(str(folder/"actuated_model.xml"))
    with np.load(folder/"motion.npz") as f:
        fps=json.loads((folder/"generation.json").read_text())["fps"]
        times,target=reference(model,f["positions_y_up"],fps)
    bound=planar_leg_bound_cm(model,target)
    summary.append(dict(skill=row["skill"],seed=row["seed"],split=row["split"],build=row["build"],
        max_bound_cm=float(bound.max()),ruled_out_keyframes=int((bound>=1).sum()),keyframes=len(times)))
(here/"leg-geometry-screen.json").write_text(json.dumps(summary,indent=2)+"\n")
for skill in sorted({r["skill"] for r in summary}):
    rows=[r for r in summary if r["skill"]==skill]
    print(skill,sum(r["ruled_out_keyframes"]>0 for r in rows),len(rows),max(r["max_bound_cm"] for r in rows))
