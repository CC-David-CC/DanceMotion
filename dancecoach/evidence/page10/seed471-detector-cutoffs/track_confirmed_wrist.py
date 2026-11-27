"""Carry an initial oblique wrist click through unordered detections and short camera gaps."""
from pathlib import Path
import json
import sys
import numpy as np

here=Path(__file__).resolve().parent
root=here.parents[2]
sys.path.insert(0,str(root/'observer/single_view'))
from triangulate import reconstruct

def read(path):
    return json.loads(path.read_text())

records=read(here/'low/predictions.json')['rows']
poses={(r['tick'],r['view']):r['poses'] for r in records}
stereo={r['frame']:r['unique'] for r in read(here/'stereo-bilateral-decisions.json')}
rig=root/'motiongpt/standing-set/candidates/raise-right-261125471/standing-controller-50hz-d450-world-arms2x/blender-views/calibration-and-joints.json'
cameras={view:{k:cam[k] for k in ('projection','world_to_camera','resolution')}
         for view,cam in read(rig)['views'].items()}
anchor_frame=1
click=np.array([153.,184.])

def track(missing):
    previous=None
    rows=[]
    for tick in sorted(stereo):
        options=poses[tick,'oblique']
        row=dict(frame=tick,oblique_xy=None,right_xyz=None)
        rows.append(row)
        if tick<anchor_frame or tick in missing or len(options)!=1 or min(options[0]['scores'][9:11])<.2:
            continue
        raw=np.asarray(options[0]['points'])[9:11]
        # Ignore COCO wrist order. Sort by horizontal coordinate for deterministic tie handling.
        xy=raw[np.argsort(raw[:,0],kind='stable')]
        if tick==anchor_frame:
            nearby=np.flatnonzero(np.linalg.norm(xy-click,axis=1)<=15)
            if len(nearby)!=1:continue
            aligned=xy[[nearby[0],1-nearby[0]]]
        else:
            if previous is None or tick-last>5:continue
            # Disjoint neighborhoods around the previously identified wrists. Each must
            # contain exactly one distinct detection; distance bound does not grow during gaps.
            radius=.5*np.linalg.norm(previous[0]-previous[1])
            candidates=[order for order in (xy,xy[::-1]) if np.all(np.linalg.norm(order-previous,axis=1)<radius)]
            if len(candidates)!=1:continue
            aligned=candidates[0]
        row['oblique_xy']=aligned[0].tolist()
        previous,last=aligned,tick
        pair=stereo[tick]
        if pair is None:continue
        # Use the frozen two-view correspondence only after assigning identity in 2D.
        index=int(np.argmin(np.linalg.norm(raw-aligned[0],axis=1)))
        front=np.asarray(poses[tick,'front'][0]['points'])[9+(index^pair['swap_front'])]
        row['right_xyz']=reconstruct(dict(front=front,oblique=aligned[0]),cameras).tolist()
    return rows

cases={'continuous':track(set())}
for length in range(1,5):
    for first in range(anchor_frame+1,max(stereo)-length+1):
        cases[f'{first}+{length}']=track(set(range(first,first+length)))
frozen=here/'confirmed-wrist-tracks.json'
frozen.write_text(json.dumps(dict(click_px=click.tolist(),anchor_frame=anchor_frame,cases=cases),separators=(',',':'))+'\n')

uv=np.asarray(read(rig)['views']['oblique']['pixels'])[::10,[21,20],:2]
with np.load(rig.parents[1]/'motion.npz') as m:
    truth=m['positions_y_up'][::10,21][:,[0,2,1]]*[1,-1,1]
scores={}
for name,rows in read(frozen)['cases'].items():
    assigned=[r for r in rows if r['oblique_xy'] is not None]
    errors=[float(100*np.linalg.norm(r['right_xyz']-truth[r['frame']])) for r in assigned if r['right_xyz'] is not None]
    wrong=0
    for r in assigned:
        right,left=np.linalg.norm(uv[r['frame']]-r['oblique_xy'],axis=1)
        wrong+=int(right>=left)
    score=dict(assigned=len(assigned),wrong_side=wrong,stereo_frames=len(errors),max_error_cm=max(errors))
    if name!='continuous':
        first,length=map(int,name.split('+'))
        score['first_return_assigned']=rows[first+length]['oblique_xy'] is not None
        score['any_return_assigned']=any(r['oblique_xy'] is not None for r in rows[first+length:])
    scores[name]=score
(here/'confirmed-wrist-scores.json').write_text(json.dumps(scores,indent=2)+'\n')
print(scores['continuous'])
for length in range(1,5):
    subset=[s for k,s in scores.items() if k.endswith('+'+str(length))]
    print(length,len(subset),sum(s['first_return_assigned'] for s in subset),sum(s['any_return_assigned'] for s in subset),sum(s['wrong_side'] for s in subset))
