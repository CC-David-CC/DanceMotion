"""Compare crop-derived wrist estimates against the same synchronized physics tick."""
from pathlib import Path
import json
import sys
import cv2
import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from score import projection,root
take,room,tick = "wave914small","speckled",0
records = json.loads((here/"detections.json").read_text())["rows"]
rig = json.loads((here.parents[2]/take/"cameras.json").read_text())
with np.load(root/rig["trial"]/"motion.npz") as motion:
    w = motion["positions_y_up"][tick,21][[0,2,1]]*[1,-1,1]
panels = []
for v,view in enumerate(("front","oblique")):
    im = cv2.imread(str(here/"inputs"/take/room/view/f"frame-{tick+1:04}.jpg"))
    selected = next(r for r in records if (r["take"],r["appearance"],r["tick"],r["view"])==(take,room,tick,view))
    if selected["native"]:
        x,y,u,z = np.round(max(selected["native"],key=lambda r:r["person_score"])["box"]).astype(int)
        cv2.rectangle(im,(x,y),(u,z),(230,230,230),1)
        for branch,color in [("mixed",(0,220,255)),("mirrored",(255,0,200))]:
            with np.load(here/branch/f"pred-{take}-{room}.npz") as pred:
                point = pred["xy"][v,tick//10,5]
            cv2.drawMarker(im,tuple(np.round(point).astype(int)),color,cv2.MARKER_CROSS,12,2)
    q = projection(rig["views"][view],tick)@np.r_[w,1]
    cv2.circle(im,tuple(np.round(q[:2]/q[2]).astype(int)),6,(255,240,0),2)
    panels.append(im)
assert cv2.imwrite(str(root/"site/10/wrist-track/speckled-crop.jpg"),np.hstack(panels))
