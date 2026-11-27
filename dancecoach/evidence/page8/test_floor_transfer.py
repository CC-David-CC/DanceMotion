"""Measure both alignments against the same withheld floor pixels in two rooms."""
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

here=Path(__file__).resolve().parent
rows=[]
for take in ("right912small","wave914small"):
    for tick in (30,90,150):
        folder=here/"floor-transfer"/take/str(tick)
        cmd=[sys.executable,str(here/"recover_floor_appearance.py"),"--take",take,"--target",str(tick),"--output",str(folder)]
        for extra in (["--rgb-only"],[]):
            subprocess.run(cmd+extra,check=True,stdout=subprocess.DEVNULL)
        actual=cv2.imread(str(folder/"held-floor-view.png"))
        masked=here.parent/"page10/gap-wrist/angle/orbit"/take/"green/rgb/oblique"/f"frame-{tick+1:04}.png"
        floor=(cv2.imread(str(masked))==[201,195,188]).all(axis=2)
        floor[:190]=False
        common=floor.copy()
        for prefix in ("rgb-",""):
            common &= cv2.imread(str(folder/(prefix+"floor-support.png")),0)>0
        row=dict(take=take,tick=tick,visible_pixels=int(floor.sum()),common_pixels=int(common.sum()))
        assert common.any()
        for label,prefix in [("rgb","rgb-"),("supplied","")]:
            prediction=cv2.imread(str(folder/(prefix+"recovered-floor.png")))
            error=np.abs(prediction[common].astype(float)-actual[common]).mean(axis=1)
            row[label]=dict(mean=float(error.mean()),within_5=float(np.mean(error<=5)))
        rows.append(row)
report=dict(method="Mean absolute RGB error on shared supported pixels of the visible lower floor. Same five source frames and 41 tracking frames for every test. Six withheld frame observations; ticks within a take are dependent.",rows=rows)
(here.parents[1]/"site/8/floor-transfer.json").write_text(json.dumps(report,indent=2)+"\n")
for r in rows:
    print(r['take'],r['tick'],round(r['common_pixels']/r['visible_pixels'],3),round(r['rgb']['mean'],2),round(r['supplied']['mean'],2))
