"""Verify the room-layout comparison and report active wrist coverage against the same physical motion."""
import json
from hashlib import sha256
from pathlib import Path

import numpy as np


def read(folder):
    record=json.loads((folder/"group-check.json").read_text())
    if sha256((folder/"training.npz").read_bytes()).hexdigest()!=record["sha256"]:
        raise ValueError(f"Image pack changed in {folder}")
    return record,json.loads((folder/"wrist-views.json").read_text())


def main():
    root=Path(__file__).resolve().parent/"dart-groups"
    original,changed=root/"wave-raise",root/"active-wrist-obstruction"
    r0,w0=read(original)
    r1,w1=read(changed)
    scenes=[]
    for r in (r0,r1):
        scenes.append([(a["id"],a["controller_trial"],a["group"],a["split_group"],a["source_start_tick"],a["source_end_tick"]) for a in r["subjects"]])
    assert scenes[0]==scenes[1]
    shift=np.array([s["translation_m"] for s in r1["subjects"]])-np.array([s["translation_m"] for s in r0["subjects"]])
    assert np.linalg.norm(shift,axis=1).min()>.01
    with np.load(original/"training.npz") as a, np.load(changed/"training.npz") as b:
        for key in ("time_s","rooms","cameras","subjects","joint_names","groups","split_groups","K","cv"):
            np.testing.assert_array_equal(a[key],b[key])
        delta=b["world_m"]-a["world_m"]-shift[None,None,:,None,:]
        worst=float(abs(delta).max())
        assert worst<1e-8
    scene_reports={}
    for folder,r,w in [(original,r0,w0),(changed,r1,w1)]:
        scene_reports[folder.name]=dict(images=sum(x["images"] for x in r["rooms"].values()),
                                       rooms=w["totals"],best_active_pair=w["pairs"][0] if w["pairs"] else None)
    (root/"comparison.json").write_text(json.dumps(dict(sources=scenes[0],translation_difference_m=shift.tolist(),
                        maximum_coordinate_difference_after_translation_m=worst,scenes=scene_reports),indent=2)+"\n")
    return scene_reports


if __name__=="__main__":
    print(main())
