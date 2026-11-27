"""Index attempted balance replays separately from training-eligible clips."""
import argparse
import json
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

from screen import HERE,BALANCE
sys.path.insert(0,str(BALANCE.parents[1]))
from pose_admission import first_pose_violation
from world_reference import SLOTS,reference,sample
from score import digest

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--bank", choices=["t2m", "omni"], default="t2m")
args = parser.parse_args()
pattern = "t2m-*261135*/*/admission.json" if args.bank == "t2m" else "omni-settled-261139/*/admission.json"
rows=[]
for record in sorted(BALANCE.glob(pattern)):
    row=json.loads(record.read_text())
    physical=row["physics"]
    folder=BALANCE.parents[1]/physical["trial"]
    source=HERE.parents[2]/row["source"]
    side=physical["stance"][row["stance"]]
    report=json.loads((folder/"report.json").read_text())
    assert digest(source/"motion.npz")==row["target_sha256"]==report["target_sha256"]
    assert digest(folder/"motion.npz")==physical["motion_sha256"]
    with np.load(folder/"floor-loads-1ms.npz") as f:
        loads=f["loads_N"]
        dt=float(f["timestep_s"])
    assert dt==.001 and len(loads)==report["steps"]
    sole_only=(loads[:,:2].sum(axis=1)>0)&(loads[:,2]==0)
    hold=side["upright_within_15deg"]
    support_steps=False
    if hold["interval_s"]:
        lo,hi=np.rint(np.array(hold["interval_s"])/dt).astype(int)
        stance=int(row["stance"]=="right")
        support_steps=bool((loads[lo:hi,stance]>0).all() and (loads[lo:hi,1-stance]==0).all())
    action=bool(side["physics_pass"] and hold["duration_s"]>=2 and support_steps and sole_only.all())
    rig=folder/"actuated_model.xml"
    assert digest(rig)==physical["rig_sha256"]
    model=mj.MjModel.from_xml_path(str(rig))
    with np.load(source/"motion.npz") as raw:
        t,ref=reference(model,raw["positions_y_up"],report["source_hz"])
    with np.load(folder/"motion.npz") as f:
        times=f["time_s"]
        violation=first_pose_violation(model,mj.MjData(model),f["realized_qpos"],times)
        xyz=f["positions_y_up"][:,SLOTS][...,[0,2,1]]*[1,-1,1]
        # Original source tempo and world coordinates, independent of the retimed support plan.
        peak=float(np.linalg.norm(xyz-sample(t,ref,times),axis=2).max())
    rows.append(dict(trial=physical["trial"],source=row["source"],build=row["build"],stance=row["stance"],
                     pose_violation=violation,source_world_peak_error_m=peak,
                     upright_hold_s=hold["duration_s"],returned_to_two_feet=physical["ended_double_support"],
                     all_steps_sole_only=bool(sole_only.all()),native_hold_contact=support_steps,
                     balance_action_pass=action,source_fidelity_pass=bool(action and violation is None and peak<.01)))
out=dict(trials=rows,balance_action_trials=[r["trial"] for r in rows if r["balance_action_pass"]],
         training_eligible=[r["trial"] for r in rows if r["source_fidelity_pass"]])
(HERE/f"{args.bank}-balance-qualification.json").write_text(json.dumps(out,indent=2)+"\n")
print(len(rows),len(out["balance_action_trials"]),len(out["training_eligible"]))
