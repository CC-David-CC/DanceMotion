"""Render the speckled raise with two wrist markers while the original anchor is linked."""
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from score import root,projection
orbit=here.parents[3]
rig=json.loads((orbit/"right912small/cameras.json").read_text())
records=json.loads((here/"flow-wrist-links.json").read_text())["right912small/speckled"]["records"]
tracked={row["tick"]:row for row in records}
out=root/"site/10/wrist-track/correction/flow-raise.mp4"
with subprocess.Popen(["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s","640x354","-r","50","-i","-","-c:v","libx264","-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(out)],stdin=subprocess.PIPE) as proc:
    for tick,t in enumerate(rig["time_s"]):
        panels=[]
        record=tracked.get(tick)
        for view in ("front","oblique"):
            path=here.parents[1]/"variation/right912small/speckled/rgb"/view/f"frame-{tick+1:04}.png"
            im=cv2.imread(str(path))
            if record:
                q=np.column_stack([record["world"],np.ones(2)]) @ projection(rig["views"][view],tick).T
                for i,pt in enumerate(q[:,:2]/q[:,2,None]):
                    center=tuple(pt.round().astype(int))
                    cv2.circle(im,center,6,[(0,240,255),(255,220,0)][i],2,cv2.LINE_AA)
                    cv2.putText(im,"AB"[i],(center[0]+8,center[1]-3),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1,cv2.LINE_AA)
            panels.append(im)
        canvas=np.zeros((354,640,3),np.uint8)
        canvas[:320]=np.hstack(panels)
        label=record["source"] if record else "Wrist identities unavailable"
        cv2.putText(canvas,f"{t:.2f} s   {label}",(12,343),cv2.FONT_HERSHEY_SIMPLEX,.59,(255,255,255),1,cv2.LINE_AA)
        proc.stdin.write(canvas.tobytes())
    proc.stdin.close()
    if proc.wait():raise RuntimeError("Video encoding failed")
