"""Localize wrist misses and compare unfiltered stereo estimates on identical boxes."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from score import geometry, projection, root

def category(point, targets, mask):
    near = np.linalg.norm(targets-point,axis=1)<=10
    if near.all(): return "near_both"
    if near[1]: return "near_right"
    if near[0]: return "near_left"
    x,y = np.rint(point).astype(int)
    return "other_foreground" if 0<=x<320 and 0<=y<320 and mask[y,x] else "background_or_outside"

pose = json.loads((here/"detections.json").read_text())
assert pose["manifest_sha256"]==hashlib.sha256((here/"boxes.json").read_bytes()).hexdigest()
detector = json.loads((here.parent/"detections.json").read_text())
rows = []
for take in ("right912small","wave914small"):
    orbit = here.parents[3]
    rig = json.loads((orbit/take/"cameras.json").read_text())
    motion = root/rig["trial"]/"motion.npz"
    assert hashlib.sha256(motion.read_bytes()).hexdigest()==rig["motion_sha256"]
    with np.load(motion) as m:
        truth = m["positions_y_up"][:,20:22][:,:,[0,2,1]]*[1,-1,1]
        np.testing.assert_allclose(m["time_s"],rig["time_s"])
    for room in ("tile","wood","speckled"):
        models = ("crop_mixed","keypointrcnn","vitpose")
        stats = {name:Counter() for name in models}
        stereo = {name:[] for name in models}
        frames = {}
        with np.load(here.parent/"mixed"/f"pred-{take}-{room}.npz") as m:
            cropped = m["xy"][:,:,5]
        for det,vp in zip(detector["rows"],pose["rows"],strict=True):
            for k in ("take","appearance","view","tick","sha256"):
                assert det[k]==vp[k]
            if (det["take"],det["appearance"])!=(take,room):continue
            tick,view = det["tick"],det["view"]
            if not det["native"]:
                assert not vp["supplied"]
                continue
            box = max(det["native"],key=lambda d:d["person_score"])
            assert box["box"]==vp["supplied"][0]["box"]
            camera = projection(rig["views"][view],tick)
            uv = np.column_stack((truth[tick],np.ones(2))) @ camera.T
            targets = uv[:,:2]/uv[:,2,None]
            im = cv2.imread(str(orbit/take/"green/rgb"/view/f"frame-{tick+1:04}.png"))
            mask = (im!=[201,195,188]).any(axis=2)
            points = [cropped[("front","oblique").index(view),tick//10],box["keypoints"][10],vp["supplied"][0]["keypoints"][10]]
            for name,point in zip(models,points):
                stats[name][category(np.array(point),targets,mask)] += 1
            frames.setdefault(tick,{})[view]=(camera,points)
        for tick,views in sorted(frames.items()):
            if len(views)!=2: continue
            cams,points = zip(views["front"],views["oblique"])
            for i,name in enumerate(models):
                g = geometry(cams,np.asarray(points)[:,i],2)
                if g: stereo[name].append(dict(tick=tick,error_cm=float(np.linalg.norm(g[0]-truth[tick,1])*100)))
        for name in models:
            pairs=stereo[name]
            row=dict(take=take,room=room,model=name,locations=dict(stats[name]),pairs=len(pairs),
                     total_ticks=len(range(0,len(truth),10)),within_10cm=sum(p["error_cm"]<=10 for p in pairs),errors=pairs)
            rows.append(row)
            print(take,room,name,row["within_10cm"],len(pairs),row["locations"])
report=dict(method="Top native person box shared by all models. Single native right-wrist output per model; positive-depth two-view triangulation without confidence or agreement filtering. In each detected image, classify within 10 px of either projected wrist first, then test predicted pixel against the rendered foreground. Near-left alone is consistent with a side error. Same ticks and JPEGs as the crop experiment.",model_files=pose["model_files"],rows=rows)
(root/"site/10/wrist-track/same-box-wrists.json").write_text(json.dumps(report,indent=2)+"\n")
