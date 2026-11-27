"""Replay qualified balance sources on their original clock with whole-body IK and bounded motors."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
MOTION = HERE.parents[2]/"motiongpt"
sys.path.insert(0, str(MOTION))
from whole_pose_trial import run

def replay(job):
    source, rig, dest, contacts = job
    run(rig, source, dest, planted=contacts, source_stance=False, feedback=False, lqr=False,
        center=False, cartesian=True, motion_contacts=contacts)

if __name__ == "__main__":
    trials = json.loads((HERE/"omni-balance-qualification.json").read_text())["trials"]
    jobs = []
    for row in trials:
        if not row["balance_action_pass"]:
            continue
        excerpt = HERE.parents[2]/row["source"]
        meta = json.loads((excerpt/"generation.json").read_text())
        parent = HERE/meta["parent_motion"]
        if sha256(parent.read_bytes()).hexdigest() != meta["parent_sha256"]:
            raise ValueError("Parent clip changed")
        dest = HERE/"omni-alignment"/excerpt.name
        source = dest/"source"
        source.mkdir(parents=True, exist_ok=True)
        window = slice(meta["first_parent_frame"], meta["first_parent_frame"]+meta["frames"])
        with np.load(parent) as full, np.load(excerpt/"motion.npz") as clip:
            np.testing.assert_array_equal(clip["positions_y_up"], full["positions_y_up"][window])
            np.savez_compressed(source/"motion.npz", positions_y_up=clip["positions_y_up"], features=full["features"][window])
        (source/"generation.json").write_text(json.dumps(meta, indent=2)+"\n")
        rig = MOTION/row["trial"]
        jobs.extend((source, rig, dest/mode, contacts) for mode, contacts in [("ik",False),("ik-contacts",True)])
    with ProcessPoolExecutor(max_workers=4) as workers:
        list(workers.map(replay,jobs))
