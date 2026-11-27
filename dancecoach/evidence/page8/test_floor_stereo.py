"""Screen floor-color proposals by stereo height on a surveyed phone pair."""
from itertools import product
import json

import cv2
import numpy as np

from floor_palette import bottom_palette
from test_floor_pitch import folder, focal, rays, render, site, u, v


def disparity(a,b):
    # The cameras are parallel with horizontal-only translation.
    matcher=cv2.StereoSGBM_create(minDisparity=0,numDisparities=128,blockSize=5,
        P1=200,P2=800,uniquenessRatio=12,speckleWindowSize=40,speckleRange=1)
    # Pad the search border; then reject coordinates that refer to padding.
    padded=[cv2.copyMakeBorder(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),0,0,128,0,cv2.BORDER_REPLICATE)
            for im in (a,b)]
    return matcher.compute(*padded)[:,128:].astype(float)/16


def observe(a,b,pitch,baseline):
    d=disparity(a,b)
    reverse=disparity(b[:,::-1],a[:,::-1])[:,::-1]
    x=np.rint(u-d).astype(int)
    reliable=(x>=2)&(x<318)&(d>1)&(abs(reverse[v,np.clip(x,0,319)]-d)<=1)
    # Test both ends of a one-pixel disparity perturbation.
    vertical_ray=rays(pitch)[2]
    above=.45+vertical_ray*focal*baseline/np.maximum(d-1,.01)
    below=.45+vertical_ray*focal*baseline/np.maximum(d+1,.01)
    return bottom_palette(a).astype(bool)&reliable&(np.maximum(abs(above),abs(below))<=.05)


if __name__=='__main__':
    rows=[]
    for pitch,distance,baseline in product([-15,0,15,25,35],[.4,5.],[.04,.12]):
        left,truth=render(pitch,distance)
        right,_=render(pitch,distance,baseline)
        accepted=observe(left,right,pitch,baseline)
        name=f'pitch{pitch}-wall{distance}-baseline{baseline}'
        cv2.imwrite(str(folder/(name+'-camera2.png')),right)
        cv2.imwrite(str(folder/(name+'-selected.png')),accepted.astype(np.uint8)*255)
        rows.append(dict(pitch=pitch,distance_m=distance,baseline_m=baseline,floor_pixels=int((truth==4).sum()),
                         accepted_floor=int((accepted&(truth==4)).sum()),accepted_other=int((accepted&(truth!=4)).sum())))
    report=dict(method="Static parallel stereo, known focal length, baseline, pitch and 45 cm camera height. Keep bottom-palette candidates within 5 cm of floor across a one-pixel disparity perturbation and a left/right disparity check. This perturbation is a sensitivity test, not a guaranteed error bound.",rows=rows)
    (site/'floor-stereo.json').write_text(json.dumps(report,indent=2)+'\n')
    for baseline in (.04,.12):
        subset=[r for r in rows if r['baseline_m']==baseline]
        print(baseline,[(r['pitch'],r['distance_m'],r['accepted_floor'],r['accepted_other']) for r in subset])
