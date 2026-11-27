"""Select distinct generated standing performances using source and three-rig physics checks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from run_standing_suite import measure
from verify_planted_trials import verify
from world_reference import SLOTS
from open_arm_transfer import wrist_path


def read_pose(path):
    with np.load(path/"motion.npz") as f:
        return f["positions_y_up"]


def standing_detail(prompt,pose):
    """Check the specific hand placement when the generator prompt requests one."""
    text=prompt.lower()
    hands,shoulders,elbows=pose[:,20:22],pose[:,16:18],pose[:,18:20]
    length=np.linalg.norm(hands-elbows,axis=2)+np.linalg.norm(elbows-shoulders,axis=2)
    if "hands on hips" in text:
        return bool(np.all(np.linalg.norm(hands-pose[:,1:3],axis=2)/length<.4))
    if "t pose" in text:
        lateral=pose[:,2]-pose[:,1]
        lateral/=np.linalg.norm(lateral,axis=1)[:,None]
        outward=np.einsum("tsd,td->ts",hands-shoulders,lateral)*[-1,1]
        return bool(np.all(outward/length>.8) and np.all(abs(hands[:,:,1]-shoulders[:,:,1])/length<.25))
    if "arms crossed" in text or "hands clasped" in text:
        # Contact-specific labels require a separate contact verifier.
        return False
    return True


def qualify(bank,skill,count):
    folder=bank/skill
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/".qualification.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return qualify_locked(bank,skill,count)


def qualify_locked(bank,skill,count):
    base=Path(__file__).resolve().parent
    rigs={}
    known=set()
    paths=[]
    for group in ("articulated-knee-margin","articulated-knee-transfer"):
        for report in sorted((base/"standing-set/whole-pose"/group/skill).glob("*/report.json")):
            r=json.loads(report.read_text())
            pose=read_pose(Path(r["source"]))
            known.add(hashlib.sha256(pose.tobytes()).hexdigest())
            paths.append(wrist_path(pose))
            rigs[report.parent.name]=Path(r["rig"])
    if set(rigs)!={"small","baseline","large"}:
        raise ValueError(f"Expected all three rigs for {skill}")
    folder=bank/skill
    folder.mkdir(parents=True,exist_ok=True)
    out=folder/"qualification.json"
    rows=json.loads(out.read_text()) if out.exists() else []
    if skill=="stand":
        for row in rows:
            if row["accepted"] and not standing_detail(row["prompt"],read_pose(folder/str(row["seed"]))):
                row.update(accepted=False,reason="requested hand placement")
        if rows:
            out.write_text(json.dumps(rows,indent=2)+"\n")
    done={r["seed"] for r in rows}
    for row in rows:
        known.add(row["group"])
        if row["accepted"]: paths.append(wrist_path(read_pose(folder/str(row["seed"]))))
    for meta in sorted(folder.glob("[0-9]*/generation.json")):
        accepted=sum(r["accepted"] for r in rows)
        src=meta.parent
        seed=int(src.name)
        if seed in done or accepted>=count or not (src/"motion.npz").is_file():continue
        raw=read_pose(src)
        group=hashlib.sha256(raw.tobytes()).hexdigest()
        motion=measure(skill,raw)
        path=wrist_path(raw)
        separation=min(float(np.linalg.norm(path-other,axis=-1).mean()) for other in paths)
        row=dict(seed=seed,group=group,prompt=json.loads(meta.read_text())["prompt"],source=motion,
                 path_separation_m=separation,accepted=False,trials={})
        if group in known:
            reason="duplicate trajectory"
        elif not motion["action_pass"] or not motion["in_place"]:
            reason="source action or stance"
        elif skill=="stand" and np.linalg.norm(path-path[0],axis=2).max()>.15:
            reason="hands leave the quiet standing pose"
        elif skill=="stand" and not standing_detail(row["prompt"],raw):
            reason="requested hand placement"
        elif separation<.02:
            reason="insufficient independent arm-path variation"
        else:
            reason=None
            for build in ("baseline","small","large"):
                trial=folder/"physics"/str(seed)/skill/build
                cmd=[sys.executable,base/"whole_pose_trial.py",rigs[build],src,trial,"--planted","--cartesian","--arm-phrase"]
                if skill=="stand":cmd.append("--hold")
                if skill in ("open-arms","right-wave"):cmd+=["--speed","0.4"]
                subprocess.run(cmd,check=True,env=dict(os.environ,OPENBLAS_NUM_THREADS="1"))
                verdict=verify(trial/"report.json")
                row["trials"][build]=verdict
                if skill=="stand":
                    with np.load(trial/"trajectory.npz") as saved:
                        actual=saved["actual"]
                    posed=np.zeros((len(actual),22,3))
                    posed[:,SLOTS]=actual[:,:,[0,2,1]]*[1,1,-1]
                    if not standing_detail(row["prompt"],posed):
                        reason="realized hand placement"
                        break
                if not verdict["passed"]:
                    reason="physics or realized action"
                    break
        row.update(reason=reason,accepted=reason is None)
        if row["accepted"]:paths.append(path)
        known.add(group)
        rows.append(row)
        tmp=out.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows,indent=2)+"\n")
        tmp.replace(out)
    return skill,sum(r["accepted"] for r in rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("bank",type=Path)
    p.add_argument("--per-skill",type=int,default=2)
    p.add_argument("--skills",nargs="+",choices=("stand","raise-left","raise-right","open-arms","right-wave"))
    a=p.parse_args()
    skills=json.loads(Path(__file__).with_name("standing-phrase-bank.json").read_text())
    with ThreadPoolExecutor(5) as pool:
        print(dict(pool.map(lambda skill:qualify(a.bank.resolve(),skill,a.per_skill),a.skills or skills)))
