"""Screen generated targets before replaying a distinct bilateral reach across three builds."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

from normalized_basic_suite import BUILDS, run
from run_standing_suite import measure
from score_proportioned_basics import sources


def wrist_path(poses):
    lateral = poses[0,2]-poses[0,1]
    lateral[1]=0.
    lateral/=np.linalg.norm(lateral)
    up=np.array([0.,1.,0.])
    path=(poses[:,20:22]-poses[:,16:18]) @ np.stack((lateral,up,np.cross(lateral,up))).T
    phase=np.linspace(0,len(path)-1,100)
    return np.column_stack([np.interp(phase,np.arange(len(path)),c)
                            for c in path.reshape(len(path),6).T]).reshape(-1,2,3)


def evaluate(bank):
    with np.load(sources["open-arms"]/"motion.npz") as f:
        baseline=wrist_path(f["positions_y_up"])
    rows=[]
    selected=None
    for file in sorted(bank.glob("*/motion.npz")):
        with np.load(file) as f:
            poses=f["positions_y_up"]
        motion=measure("open-arms",poses)
        separation=np.linalg.norm(wrist_path(poses)-baseline,axis=-1).mean()
        rows.append(dict(seed=int(file.parent.name),trajectory_hash=hashlib.sha256(poses.tobytes()).hexdigest(),
                         phase_aligned_mean_wrist_difference_m=float(separation),motion=motion))
        if selected is None and motion["action_pass"] and motion["in_place"] and separation>=.03:
            selected=file.parent
    (bank/"source-screen.json").write_text(json.dumps(rows,indent=2)+"\n")
    if selected is None:
        print("No distinct qualifying source in",bank)
        return
    rng=np.random.default_rng(26112614)
    cases=[("open-arms",selected,build,"adult-mri",int(rng.integers(2**32)),float(rng.uniform(.9,1.1))) for build in BUILDS]
    with ThreadPoolExecutor(3) as pool:
        trials=list(pool.map(run,cases))
    (bank/"transfer.json").write_text(json.dumps(trials,indent=2)+"\n")
    print(selected.name,[(r["build"],r["passed"]) for r in trials])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank",type=Path)
    evaluate(parser.parse_args().bank.resolve())
