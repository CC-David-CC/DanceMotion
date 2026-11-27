"""Use a ray-rendered empty room to evaluate floor selection with camera tilt."""
from itertools import product
import json
from pathlib import Path

import cv2
import numpy as np

from floor_palette import bottom_palette

here=Path(__file__).resolve().parent
site=here.parents[1]/'site/8'
folder=here/'floor-pitch'
folder.mkdir(exist_ok=True)
v,u=np.mgrid[:320,:320]
focal=160/np.tan(np.deg2rad(55)/2)
horizontal=(u-159.5)/focal
vertical=(159.5-v)/focal


def rays(pitch):
    angle=np.deg2rad(pitch)
    return np.stack([horizontal,np.cos(angle)-vertical*np.sin(angle),np.sin(angle)+vertical*np.cos(angle)])


def render(pitch,wall_distance,lateral=0.,camera_height=.45):
    direction=rays(pitch)
    origin=np.array([lateral,6-wall_distance,camera_height])[:,None,None]
    with np.errstate(divide='ignore'):
        hits=np.stack([(limit-origin[k])/direction[k] for k,limit in
                       [(0,-6),(0,6),(1,-6),(1,6),(2,0),(2,3)]])
    hits[hits<=0]=np.inf
    surface=np.argmin(hits,axis=0)
    x,y,z=origin+direction*hits.min(axis=0)
    row=np.floor(y/.25)
    floor=110+9*np.sin(9*x+23*y)+7*(row%3)-40*(((y/.25)%1<.045)|(((x/1.8+.5*(row%2))%1)<.012))
    stripe=np.where(surface<2,y,x)
    wall=158+17*np.cos(stripe*2)-30*((stripe%1.25)<.035)-27*(z<.14)
    intensity=np.where(surface==4,floor,np.where(surface==5,175,wall))
    return np.stack([intensity*.88,intensity,intensity*1.06],axis=-1).astype('uint8'),surface


if __name__ == '__main__':
    results=[]
    for pitch,distance in product([-15,0,15,25,35],[.4,5.]):
        image,surface=render(pitch,distance)
        mask=bottom_palette(image).astype(bool)
        name=f'pitch{pitch}-wall{distance}'
        cv2.imwrite(str(folder/(name+'.png')),image)
        np.savez_compressed(folder/(name+'.npz'),surface=surface,raw_mask=mask)
        for bias in (-3,0,3):
            direction=rays(pitch+bias)
            # Only consider rays confidently below horizontal given a 3 degree orientation bound.
            down=direction[2]/np.linalg.norm(direction,axis=0)<-np.sin(np.deg2rad(3))
            candidate=mask&down if down[-12:].mean()>=.9 else np.zeros_like(mask)
            results.append(dict(pitch_deg=pitch,wall_distance_m=distance,orientation_bias_deg=bias,
                floor_pixels=int((surface==4).sum()),raw_selected=int(mask.sum()),raw_nonfloor=int((mask&(surface!=4)).sum()),
                gated_selected=int(candidate.sum()),gated_nonfloor=int((candidate&(surface!=4)).sum())))
    report=dict(method="Ten synthetic empty-room views at 0.45 m camera height and 55 degree vertical field of view. RGB bottom-edge selection with optional orientation and intrinsics. Require 90% of bottom-strip rays at least three degrees below horizontal; discard other rays. Ray-hit labels used for scoring.",rows=results)
    (site/'floor-pitch.json').write_text(json.dumps(report,indent=2)+'\n')
    for r in results:
        if r['orientation_bias_deg']==0:print(r)
