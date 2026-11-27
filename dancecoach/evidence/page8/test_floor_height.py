"""Estimate floor distance independently across image regions using calibrated stereo and gravity."""
import json
from itertools import product
from pathlib import Path

import cv2
import numpy as np
from floor_palette import bottom_palette
from test_floor_pitch import focal, rays, render, site, u, v
from test_floor_stereo import disparity

folder=Path(__file__).resolve().parent/'height-transfer'
folder.mkdir(exist_ok=True)


def estimate(left,right,pitch,baseline):
    d=disparity(left,right)
    reverse=disparity(right[:,::-1],left[:,::-1])[:,::-1]
    x=np.rint(u-d).astype(int)
    down=-rays(pitch)[2]
    good=(d>=4)&(x>=2)&(x<318)&(down>0)&(abs(d-reverse[v,np.clip(x,0,319)])<=1)&bottom_palette(left).astype(bool)
    h=focal*baseline*down/np.maximum(d,1)
    # Require agreement across separated rows as a vertical wall can mimic one floor stripe.
    cells=[]
    for row,col in product(range(8),range(4)):
        keep=good&(v//40==row)&(u//80==col)
        if keep.sum()>=40:
            cells.append((row,col,float(np.median(h[keep]))))
    if not cells:
        return dict(height_m=None,reason='Insufficient stereo samples')
    median=np.median([value for _,_,value in cells])
    consensus=[(r,c,val) for r,c,val in cells if abs(val-median)<=.08*median]
    rows={r for r,_,_ in consensus}
    cols={c for _,c,_ in consensus}
    accepted=len(rows)>=3 and max(rows)-min(rows)>=2 and len(cols)>=3 and len(consensus)>=.7*len(cells)
    return dict(height_m=float(np.median([val for _,_,val in consensus])) if accepted else None,
                reason='Consistent horizontal surface' if accepted else 'Insufficient spatial agreement',
                eligible_cells=len(cells),consistent_cells=len(consensus))


cases=[]
for index,(height,pitch,distance) in enumerate(product([.3,.45,.9],[-15,0,15,25,35],[.4,5.])):
    left,truth=render(pitch,distance,camera_height=height)
    right,_=render(pitch,distance,.12,camera_height=height)
    pred=estimate(left,right,pitch,.12)
    cv2.imwrite(str(folder/f'{index}-left.png'),left)
    cv2.imwrite(str(folder/f'{index}-right.png'),right)
    cases.append(dict(case=index,**pred))
(folder/'decisions.json').write_text(json.dumps(cases,indent=2)+'\n')
cases=json.loads((folder/'decisions.json').read_text())
for row,(height,pitch,distance) in zip(cases,product([.3,.45,.9],[-15,0,15,25,35],[.4,5.]),strict=True):
    _,truth=render(pitch,distance,camera_height=height)
    row.update(actual_height_m=height,pitch_deg=pitch,wall_distance_m=distance,visible_floor_pixels=int((truth==4).sum()))
    if row['height_m'] is not None:row['error_cm']=100*(row['height_m']-height)
(site/'floor-height-transfer.json').write_text(json.dumps(dict(method="12 cm rectified baseline and supplied pitch and intrinsics. Median camera-relative heights in spatial cells. Require agreement in at least 70% of supported cells, across three row and column bands. No camera height supplied to estimator.",rows=cases),indent=2)+'\n')
print([(r['actual_height_m'],r['pitch_deg'],r['wall_distance_m'],round(r['error_cm'],2),r['visible_floor_pixels']) for r in cases if 'error_cm' in r])
print(sum(r['visible_floor_pixels']>0 for r in cases),'visible')
