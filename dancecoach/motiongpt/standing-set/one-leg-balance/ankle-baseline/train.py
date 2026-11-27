"""Fit view-specific ankle appearance and position priors on three separate motion sources."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

out=Path(__file__).resolve().parent
motiongpt=out.parents[2]
stand=motiongpt/'standing-set'
sources={'bend':stand/'candidates/stand-261125410/standing-controller-50hz-d450-arm-gravity-body1.0-arm1.0-thigh1.1-shin1.0-torso1.0-scaled-gains-bend',
         'raise':stand/'raise-right/standing-controller-50hz-d450-world-arms2x',
         'walk':motiongpt.parent/'evidence/kimodo/walk-turn/actuated-initial-speed-ankle-balance-support-lean-pelvis-posed-source-lean-drive-50hz'}
calpath=sources['raise']/'blender-views/calibration-and-joints.json'
cal=json.loads(calpath.read_text())['views']
cams=('front','oblique')
patches={(c,j):[] for c in cams for j in range(2)}
locations={k:[] for k in patches}
manifest=[]
radius=14
cv2.setNumThreads(1)
for name,trial in sources.items():
    dest=out/name
    dest.mkdir(exist_ok=True)
    subprocess.run([sys.executable,str(motiongpt/'render_bend_skin.py'),'--plain','--trial',str(trial),
                    '--calibration',str(calpath),'--frames-dir',str(dest),'--output',str(dest/'paired.mp4'),
                    '--black-background','--stride','10'],check=True)
    with np.load(trial/'motion.npz') as data:
        xyz=data['positions_y_up'][::10,:,[0,1,2]][:,:,[0,2,1]]*[1,-1,1]
    manifest.append(dict(source=name,trial=str(trial.relative_to(motiongpt.parent)),frames_per_view=len(xyz),
                         trajectory_sha256=hashlib.sha256((trial/'motion.npz').read_bytes()).hexdigest()))
    for c in cams:
        m=np.array(cal[c]['projection'])@np.array(cal[c]['world_to_camera'])
        for i,pose in enumerate(xyz):
            image=cv2.imread(str(dest/c/f'frame-{10*i+1:04d}.png'))
            if pose[0,2]<.7:
                continue
            yy,xx=np.nonzero(image.max(2)>8)
            if not len(xx):
                continue
            h=yy.max()-yy.min()
            base=np.array([np.median(xx[yy>yy.min()+.7*h]), yy.max()])
            for j,p in enumerate(pose[7:9]):
                q=m@np.r_[p,1.]
                xy=(1+q[:2]/q[3]*[1,-1])*160
                x,y=np.rint(xy).astype(int)
                if q[3]>0 and radius<=min(x,y) and max(x,y)<320-radius:
                    patch=image[y-radius:y+radius+1,x-radius:x+radius+1]
                    patches[c,j].append(patch)
                    locations[c,j].append((xy-base)/h)
bank={}
cv2.setRNGSeed(145)
for (cam,j),items in patches.items():
    data=np.stack(items).reshape(len(items),-1).astype(np.float32)
    _,labels,centers=cv2.kmeans(data,12,None,(cv2.TERM_CRITERIA_MAX_ITER,40,0),1,cv2.KMEANS_PP_CENTERS)
    selected=[]
    for i,center in enumerate(centers):
        group=data[labels.ravel()==i]
        selected.append(group[np.argmin(((group-center)**2).sum(1))])
    bank[f'{cam}{j}']=np.stack(selected).reshape(12,2*radius+1,2*radius+1,3).astype(np.uint8)
    bank[f'{cam}{j}_offset']=np.median(locations[cam,j],axis=0)
np.savez_compressed(out/'ankles.npz',**bank)
(out/'training.json').write_text(json.dumps(dict(sources=manifest,examples={f'{c}{j}':len(v) for (c,j),v in patches.items()},
    cameras=cams,patch_radius=radius,method='Per-view and side: 12 cluster medoids of ankle-centered RGB patches. Foreground lower-body median x and lowest y anchor the learned height-normalized position prior.'),indent=2)+'\n')
