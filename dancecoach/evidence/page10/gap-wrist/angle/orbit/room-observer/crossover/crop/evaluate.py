"""Invert crop coordinates, score paired wrists and audit detection against visible actor masks."""
import json
import sys
from pathlib import Path
import cv2
import numpy as np
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from score import score,root

for folder in ("mixed","mirrored"):
    (here/folder).mkdir(exist_ok=True)
    for path in (here/"raw"/folder).glob("pred-*.npz"):
        with np.load(path) as d:
            xy = d["xy"]
        with np.load(here/path.name.replace("pred-","transform-")) as d:
            scale,dx,dy = d["affine"].transpose(2,0,1)
        restored = (xy-np.stack([dx,dy],axis=-1)[:,:,None,:])/scale[:,:,None,None]
        np.savez_compressed(here/folder/path.name,xy=restored)

rows = score(here,("tile","wood","speckled"))
detections = json.loads((here/"detections.json").read_text())
# A second observer uses COCO wrist landmarks directly from the frozen detector.
# A reflected anatomical left wrist maps to the original right wrist.
for branch,index in [("mixed",10),("mirrored",9)]:
    dest = here/"detector-wrist"/branch
    dest.mkdir(parents=True,exist_ok=True)
    for row in rows:
        xy = np.full((2,row["sampled"],6,2),np.nan)
        for r in detections["rows"]:
            if (r["take"],r["appearance"])!=(row["take"],row["room"]): continue
            candidates = r["native" if branch=="mixed" else "flip"]
            if candidates:
                point = list(max(candidates,key=lambda d:d["person_score"])["keypoints"][index])
                if branch=="mirrored": point[0] = 319-point[0]
                xy[("front","oblique").index(r["view"]),r["tick"]//10,5] = point
        np.savez_compressed(dest/f"pred-{row['take']}-{row['room']}.npz",xy=xy)
direct = score(here/"detector-wrist",("tile","wood","speckled"))
for row in rows:
    selected = [r for r in detections["rows"] if r["take"]==row["take"] and r["appearance"]==row["room"]]
    assert len(selected)==2*row["sampled"]
    ious = []
    for r in selected:
        if not r["native"]:
            ious.append(0)
            continue
        path = here.parents[2]/r["take"]/"green/rgb"/r["view"]/f"frame-{r['tick']+1:04}.png"
        im = cv2.imread(str(path))
        y,x = np.where((im!=[201,195,188]).any(axis=-1))
        ref = np.array([x.min(),y.min(),x.max()+1,y.max()+1])
        box = np.array(max(r["native"],key=lambda d:d["person_score"])["box"])
        intersection = np.maximum(0,np.minimum(ref[2:],box[2:])-np.maximum(ref[:2],box[:2])).prod()
        union = np.prod(ref[2:]-ref[:2])+np.prod(box[2:]-box[:2])-intersection
        ious.append(intersection/union)
    row.update(images=len(selected),boxes=sum(bool(r["native"]) for r in selected),
               boxes_iou_at_least_half=sum(float(i)>=.5 for i in ious))
    print(*(row[k] for k in ("take","room","images","boxes","boxes_iou_at_least_half","within_10cm","paired","sampled")))
report = dict(method="Frozen texture pair, highest native Keypoint R-CNN box at score >=0.5, long side scaled to 244px; inverse warp to full-image pixels before 4px consensus and triangulation. Per-view box recall compares against the synthetic foreground bounding rectangle at IoU >=0.5.",detector_sha256=detections["sha256"],results=rows,direct_detector_wrist=direct)
(root/"site/10/wrist-track/room-crop.json").write_text(json.dumps(report,indent=2)+"\n")
