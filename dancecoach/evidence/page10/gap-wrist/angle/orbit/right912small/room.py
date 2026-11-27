"""Composite the skinned foreground over a room fixed in calibrated world coordinates."""
from pathlib import Path
import argparse
import json
import cv2
import numpy as np

here=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--capture',type=Path,default=here)
parser.add_argument('--appearance',choices=['tile','wood','speckled'],default='tile')
parser.add_argument('--output',type=Path,help='Directory containing the generated rgb views')
parser.add_argument('--stride',type=int,default=1)
args=parser.parse_args()
if args.stride < 1: parser.error('stride must be positive')
here=args.capture
rig=json.loads((here/'cameras.json').read_text())
v,u=np.mgrid[:320,:320]
clip=np.stack([(u+.5)/160-1,1-(v+.5)/160,np.zeros_like(u),np.ones_like(u)]).reshape(4,-1)
for view,cam in rig['views'].items():
    src=sorted((here/'green/rgb'/view).glob('*.png'))
    assert len(src)==len(rig['time_s'])
    dest=(args.output or here/'room')/'rgb'/view
    dest.mkdir(parents=True,exist_ok=True)
    for i,p in enumerate(src):
        if i % args.stride: continue
        mat=np.asarray(cam['world_to_camera'])
        ext=mat[i] if mat.ndim==3 else mat
        if i==0 or mat.ndim==3:
            origin=np.linalg.inv(ext)[:3,3]
            world=np.linalg.solve(np.array(cam['projection'])@ext,clip)
            direction=world[:3]/world[3]-origin[:,None]
            # Inside a 12 m square room. Pick the nearest forward floor or wall.
            with np.errstate(divide='ignore',invalid='ignore'):
                hit=np.stack([(s*6-origin[a])/direction[a] for a,s in ((0,1),(0,-1),(1,1),(1,-1))]
                             +[-origin[2]/direction[2]])
            hit[hit<=0]=np.inf
            face=hit.argmin(axis=0)
            xyz=origin[:,None]+direction*hit.min(axis=0)
            x,y,z=xyz
            stripe=np.where(face<2,y,x)
            wall=135+16*(np.floor(stripe/.8)%2)+12*(np.floor(z/.9)%2)
            floor=68+28*((np.floor(x/.7)+np.floor(y/.7))%2)
            if args.appearance=='wood':
                # Stagger board ends by row, with fine grain along each plank.
                row=np.floor(y/.25)
                seam=((y/.25)%1<.045)|(((x/1.8+.5*(row%2))%1)<.012)
                floor=110+9*np.sin(9*x+23*y)+7*(row%3)-40*seam
                wall=158+17*np.cos(stripe*2)-30*((stripe%1.25)<.035)-27*(z<.14)
            if args.appearance=='speckled':
                # Deterministic flecks anchored to floor coordinates, painted masonry walls.
                cell_x,cell_y=np.floor(22*x),np.floor(22*y)
                fleck=np.mod(np.sin(cell_x*23.1+cell_y*53.7)*43758.5453,1)
                floor=154+28*(fleck>.83)-45*(fleck<.13)
                wall=110+24*np.sin(z*1.4)-12*((z%.55)<.018)
            texture=np.where(face==4,floor,wall).reshape(320,320)
            bg=np.uint8(np.stack([texture*.88,texture,texture*1.06],axis=-1))
        img=cv2.imread(str(p))
        mask=np.all(img==[201,195,188],axis=-1)
        img[mask]=bg[mask]
        assert cv2.imwrite(str(dest/p.name),img)
