"""Cross independent initial pixel offsets on two synchronized camera tracks."""
import json
import hashlib
from pathlib import Path
import sys
from itertools import product

import cv2
import numpy as np
from wrist_patch import track

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'observer/single_view'))
from triangulate import reconstruct

folder=here/'raise-471-projections'
control=json.loads((folder/'wrist-patch-adaptive.json').read_text())['observations']
views=list(control)
offsets={'center':(0,0)}
for size in [2,5,8]:
    for direction,(dx,dy) in dict(left=(-1,0),right=(1,0),up=(0,-1),down=(0,1)).items():
        offsets[f'{direction} {size}']=(dx*size,dy*size)
tracks={}
cams={}
cv2.setNumThreads(2)
for alias,view in zip(('front','oblique'),views):
    folder_view=folder/'rgb-50hz-samples'/view
    cap=json.loads((folder_view/'capture.json').read_text())
    w,h=cap['design']['resolution_px']
    cams[alias]=dict(projection=cap['projection'],world_to_camera=cap['samples'][0]['world_to_camera'],
                     resolution=[480,round(480*h/w)])
    seed=np.array(control[view][0]['xy'])
    files=[folder_view/Path(s['filename']).with_suffix('.jpg') for s in cap['samples']]
    tracks[alias]={key:track(files,seed+offset,True) for key,offset in offsets.items()}
    assert tracks[alias]['center']==control[view]
frozen=folder/'wrist-offset-tracks.json'
frozen.write_text(json.dumps(dict(views=views,offsets=offsets,tracks=tracks),separators=(',',':'))+'\n')
truth=np.load(folder/'arm-projections.npz')['world_arm_xyz_m'][:,2]
summaries=[]
all_xyz={}
for a,b in product(offsets,repeat=2):
    selected=dict(front=tracks['front'][a],oblique=tracks['oblique'][b])
    stop=min(map(len,selected.values()))
    uv={v:np.array([r['xy'] for r in samples[1:stop]]).reshape(-1,2) for v,samples in selected.items()}
    xyz=reconstruct(uv,cams)
    keep=np.ones(len(xyz),bool)
    for v,c in cams.items():
        matrix=np.asarray(c['projection'])@c['world_to_camera']
        clip=xyz@matrix[:,:3].T+matrix[:,3]
        xy=(1+clip[:,:2]/clip[:,3:4]*[1,-1])*np.asarray(c['resolution'])/2
        keep &= (clip[:,3]>0)&(np.linalg.norm(xy-uv[v],axis=1)<=3)
    err=100*np.linalg.norm(xyz-truth[1:stop],axis=1)
    good=keep & (err<=5)
    peak=float(err[144]) if len(err)>=145 and keep[144] else None
    summaries.append(dict(camera488=a,camera662=b,accepted=int(keep.sum()),within_5cm=int(good.sum()),
                          accepted_over_5cm=int((keep & ~good).sum()),peak_error_cm=peak))
    all_xyz[f'{a}_{b}']=np.column_stack((xyz,keep,err))
np.savez_compressed(folder/'wrist-offset-trajectories.npz',**all_xyz)
report=dict(frozen_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest(),sample_count=269,views=views,offsets=offsets,cases=summaries)
(folder/'wrist-offset-results.json').write_text(json.dumps(report,indent=2)+'\n')
for size in [0,2,5,8]:
    rows=[r for r in summaries if all(max(map(abs,offsets[r[c]]))==size for c in ('camera488','camera662'))]
    print(size,len(rows),np.median([r['within_5cm'] for r in rows]),sum(r['peak_error_cm'] is not None and r['peak_error_cm']<=5 for r in rows),sum(r['accepted_over_5cm'] for r in rows))
