"""Score bottom-edge RGB floor masks against simulator ray hits and actor masks."""
from pathlib import Path
import json
import subprocess
import sys

import cv2
import numpy as np

here=Path(__file__).resolve().parent
rows=[]
for take in ("right912small","wave914small"):
    capture=here.parent/"page10/gap-wrist/angle/orbit"/take
    for tick in (30,90,150):
        folder=here/"floor-transfer"/take/str(tick)
        subprocess.run([sys.executable,str(here/"recover_floor_appearance.py"),"--rgb-only","--bottom-palette",
                        "--target",str(tick),"--take",take,"--output",str(folder)],stdout=subprocess.DEVNULL,check=True)
        report=json.loads((folder/"palette-floor-appearance.json").read_text())
        rows.append(dict(take=take,tick=tick,coverage=report["fraction_scored"],mae=report["mean_absolute_rgb_error"]))
    # Only evaluation uses the renderer's plane locations, camera and actor mask.
    rig=json.loads((capture/"cameras.json").read_text())['views']['oblique']
    v,u=np.mgrid[:320,:320]
    pixels=np.stack([(u+.5)/160-1,1-(v+.5)/160,np.zeros_like(u),np.ones_like(u)]).reshape(4,-1)
    counts=dict(floor=0,selected_floor=0,selected_actor=0,selected_wall=0)
    for source in report['source_ticks']:
        ext=np.asarray(rig['world_to_camera'][source])
        origin=np.linalg.inv(ext)[:3,3]
        world=np.linalg.solve(np.asarray(rig['projection'])@ext,pixels)
        directions=world[:3]/world[3]-origin[:,None]
        with np.errstate(divide="ignore",invalid="ignore"):
            t=-origin[2]/directions[2]
            hit=origin[:,None]+directions*t
        floor=((t>0)&(abs(hit[0])<=6)&(abs(hit[1])<=6)).reshape(320,320)
        actor=np.any(cv2.imread(str(capture/f'green/rgb/oblique/frame-{source+1:04}.png'))!=[201,195,188],axis=2)
        selected=cv2.imread(str(folder/f'palette-source-mask-{source}.png'),0)>0
        for name,mask in [('floor',floor&~actor),('selected_floor',selected&floor&~actor),
                          ('selected_actor',selected&actor),('selected_wall',selected&~floor&~actor)]:
            counts[name]+=int(mask.sum())
    for row in rows:
        if row['take']==take:row['source_pixel_counts']=counts
site=here.parents[1]/'site/8'
(site/'floor-palette.json').write_text(json.dumps(dict(method='12 bottom rows, 8-level RGB bins recurring in at least 0.5% of that strip. Source mask counts pooled over five source frames per room.',rows=rows),indent=2)+'\n')
for row in rows:print(row)
