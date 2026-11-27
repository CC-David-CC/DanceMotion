"""Index completed clean captures by source performance for training and evaluation."""
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np


def check_camera_pairs(archive):
    """Triangulate the stored pixel labels using the intrinsics at packed resolution."""
    matrices=archive["K_rgb"] @ archive["cv"]
    labels=archive["joints_rgb_px"]
    world=archive["xyz"]
    worst=0.
    for room in range(len(matrices)):
        for pair in combinations(range(matrices.shape[2]),2):
            equations=[]
            for camera in pair:
                p=matrices[room,:,camera]
                uv=labels[room,:,camera]
                for axis in (0,1):
                    equations.append(uv[:,:,axis,None]*p[:,None,2,:]-p[:,None,axis,:])
            _,_,vh=np.linalg.svd(np.stack(equations,axis=-2))
            recovered=vh[:,:,-1,:3]/vh[:,:,-1,3:]
            error=np.linalg.norm(recovered-world,axis=-1).max()
            if not np.isfinite(error) or error>=.0001:
                raise ValueError(f"Packed calibration failed in room {room}, pair {pair} at {error} m")
            worst=max(worst,float(error))
    return worst


def index(root, train, held_out, remote_root):
    rows=[]
    assigned={}
    for split,names in (("train",train),("held_out",held_out)):
        for name in names:
            folder=root/name
            record=json.loads((folder/"motion-check.json").read_text())
            rig=json.loads((folder/"rig-report.json").read_text())
            check=json.loads((folder/"capture-check.json").read_text())
            if record["admission"]["accepted"] is not True:
                raise ValueError(f"Rejected performance: {name}")
            with np.load(folder/"motion.npz") as source:
                group=hashlib.sha256(source["positions_y_up"].tobytes()).hexdigest()
            if assigned.setdefault(group,split)!=split:
                raise ValueError(f"Source performance appears across splits: {name}")
            with np.load(folder/"training.npz") as f:
                if f["group"].item()!=group:
                    raise ValueError(f"Packed source ID mismatch: {name}")
                rooms,ticks,cameras,h,w,channels=f["rgb"].shape
                assert (rooms,cameras,h,w,channels)==(2,4,48,64,3)
                assert f["joints_rgb_px"].shape==(rooms,ticks,cameras,22,2)
                assert f["xyz"].shape==(ticks,22,3) and np.allclose(np.diff(f["time_s"]),.02)
                assert all(check[r]["images"]==ticks*cameras for r in f["rooms"].tolist())
                rows.append(dict(take=name,skill=record["physics"]["skill"],split=split,group=group,
                                 mass_profile=rig["segment_masses"]["profile"],mass_kg=rig["mass_kg"],
                                 mass_seed=rig["segment_masses"].get("variation_seed"),
                                 packed=f"{name}/training.npz",original_capture=f"{remote_root}/{name}",
                                 ticks=ticks,images=rooms*ticks*cameras,rooms=f["rooms"].tolist(),
                                 cameras=f["cameras"].tolist(),peak_cm=record["physics"]["peak_cm"],
                                 final_cm=record["physics"]["final_cm"],
                                 max_exact_label_triangulation_error_m=check_camera_pairs(f)))
    return dict(hz=50,joint_slots=22,distinct_physical_landmarks=20,world_units="metres",
                target="powered MuJoCo replay",rows=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--train",nargs="+",required=True)
    p.add_argument("--held-out",nargs="+",required=True)
    p.add_argument("--remote-root",required=True)
    a=p.parse_args()
    result=index(a.root,a.train,a.held_out,a.remote_root)
    (a.root/"dataset.json").write_text(json.dumps(result,indent=2)+"\n")
