"""Build label-free wrist links before scoring a simulated one-click correction per clip."""
import json
from pathlib import Path
import shutil
import sys
import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from score import root,projection

out = root/"site/10/wrist-track/correction"
out.mkdir(exist_ok=True)
pairs = json.loads((here/"unlabeled-pairs.json").read_text())
decisions = {}
for take in ("right912small","wave914small"):
    rig = json.loads((here.parents[3]/take/"cameras.json").read_text())
    for room in ("tile","wood","speckled"):
        bank = {p["tick"]:p for p in pairs if (p["take"],p["room"])==(take,room)}
        frames = []
        last = None
        for tick in range(0,len(rig["time_s"]),10):
            pair = bank.get(tick)
            frame = dict(tick=tick, time_s=rig["time_s"][tick], status="missing pair")
            if pair and pair["residual_px"]<=5:
                points = np.array(pair["world"])
                frame.update(status="needs identification",world=points.tolist(),uv={})
                for view,c in rig["views"].items():
                    q = np.column_stack([points,np.ones(2)]) @ projection(c,tick).T
                    frame["uv"][view] = (q[:,:2]/q[:,2,None]).tolist()
                if last and tick-last["tick"]<=20:
                    distances = np.linalg.norm(np.array(last["world"])[:,None]-points[None,:],axis=2)
                    costs = [max(distances[0,i],distances[1,1-i]) for i in (0,1)]
                    best = int(np.argmin(costs))
                    if min(costs)<=2*(tick-last["tick"])/50 and abs(costs[0]-costs[1])>=.08:
                        frame.update(previous_tick=last["tick"],flip=best,status="linked")
                last=frame
            elif pair:
                frame["status"]="camera disagreement"
            frames.append(frame)
        decisions[take+"/"+room] = frames
frozen = here/"wrist-links.json"
frozen.write_text(json.dumps(decisions,separators=(",",":"))+"\n")
rows = []
for key,frames in json.loads(frozen.read_text()).items():
    take,room = key.split("/")
    rig = json.loads((here.parents[3]/take/"cameras.json").read_text())
    with np.load(root/rig["trial"]/"motion.npz") as m:
        right = m["positions_y_up"][:,21][:,[0,2,1]]*[1,-1,1]
        left = m["positions_y_up"][:,20][:,[0,2,1]]*[1,-1,1]
    first = next(f for f in frames if "world" in f)
    t = first["tick"]
    # Perfect reviewer side identification at the first eligible instant only.
    index = int(np.argmin(np.linalg.norm(np.array(first["world"])-right[t],axis=1)))
    named = {t:index}
    checks = []
    for f in frames:
        if f.get("previous_tick") not in named: continue
        t = f["tick"]
        index = named[f["previous_tick"]]^f["flip"]
        named[t] = index
        p = f["world"][index]
        er = float(100*np.linalg.norm(p-right[t]))
        el = float(100*np.linalg.norm(p-left[t]))
        checks.append(dict(tick=t,error_cm=er,closer_to_right=er<el))
    rows.append(dict(take=take,room=room,anchor_tick=first["tick"],later_samples=sum(f["tick"]>first["tick"] for f in frames),
                     linked=len(checks),within_10cm=sum(c["error_cm"]<=10 for c in checks),
                     closer_to_right=sum(c["closer_to_right"] for c in checks),checks=checks))
    print(take,room,rows[-1]["linked"],rows[-1]["within_10cm"],rows[-1]["closer_to_right"])
report=dict(method="One simulated reviewer selection at first eligible tick, excluded from scoring. Maximum stereo residual 5px, gap 0.4s, speed 2m/s, at least 8cm advantage for chosen assignment by worst wrist displacement. No labels after anchor. Two synthetic takes repeated in three rooms.",rows=rows)
(out/"scores.json").write_text(json.dumps(report,indent=2)+"\n")
# Replay the speckled wave, where the earlier pipeline lost the wrists.
frames = decisions["wave914small/speckled"]
(out/"frames.json").write_text(json.dumps(frames,separators=(",",":"))+"\n")
for view in ("front","oblique"):
    shutil.copytree(here.parent/"inputs/wave914small/speckled"/view,out/view,dirs_exist_ok=True)
