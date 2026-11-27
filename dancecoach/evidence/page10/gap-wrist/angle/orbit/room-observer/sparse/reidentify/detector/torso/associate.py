"""Freeze wrist proposals from detector pixels, initial side axes and calibration only."""
from itertools import product
from pathlib import Path
import argparse,json,sys
import numpy as np

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[9]/'motiongpt/ensemble-pilot'))
from pair_views import intersect

def geometry(cams,centers,pixels):
    if not np.all((pixels>=0)&(pixels<320)):return None
    xyz=intersect(cams,pixels)
    if xyz is None:return None
    a,b=xyz-centers
    if np.degrees(np.arctan2(np.linalg.norm(np.cross(a,b)),a@b))<1:return None
    projections=[m@np.r_[xyz,1] for m in cams]
    return xyz,max(np.linalg.norm(q[:2]/q[2]-p) for q,p in zip(projections,pixels))

def direction(a,b):
    delta=b-a
    return delta/max(np.linalg.norm(delta),1e-9)

parser=argparse.ArgumentParser()
group=parser.add_mutually_exclusive_group()
group.add_argument('--crop',action='store_true')
group.add_argument('--box',action='store_true')
group.add_argument('--mirror',action='store_true')
group.add_argument('--vitpose',action='store_true')
group.add_argument('--transfer',choices=['detected','full'])
args=parser.parse_args()
output_dir=here
for enabled,directory in [(args.crop,'crop'),(args.box,'box'),(args.mirror,'box/mirror'),(args.vitpose,'box/vitpose')]:
    if enabled:
        output_dir=here/directory
if args.transfer:
    output_dir=here/'box/vitpose/transfer'/args.transfer
anchors=json.loads((here/'anchors.json').read_text())
rows=[]
for folder in ([output_dir] if output_dir!=here else [here,here.parent]):
    rows.extend(json.loads((folder/'detections.json').read_text())['rows'])
if args.crop:
    rectangles={r['path']:r for r in json.loads((output_dir/'rectangles.json').read_text())}
    for r in rows:
        rect=rectangles["{take}/{appearance}/{view}/frame-{frame:04d}.jpg".format(**r,frame=r['tick']+1)]
        for p in r['native']:
            p['keypoints']=((np.array(p['keypoints'])+.5)*rect['side']/320-.5+[rect['x'],rect['y']]).tolist()
lookup={(r['take'],r['appearance'],r['tick'],r['view']):r for r in rows}
output=[]
for take,app in sorted({key[:2] for key in lookup}):
    rig=json.loads((here.parents[4]/take/'cameras.json').read_text())
    for tick in range(0,len(rig['time_s']),10):
        cams=[];centers=[];persons=[]
        for name in ('front','oblique'):
            cam=rig['views'][name]
            ext=np.array(cam['world_to_camera']).reshape(-1,4,4)
            ext=ext[0 if len(ext)==1 else tick]
            m=np.array(cam['projection'])@ext
            cams.append(np.stack([(m[3]+m[0])*160,(m[3]-m[1])*160,m[3]]))
            centers.append(np.linalg.inv(ext)[:3,3])
            record=lookup[take,app,tick,name]
            people=record['supplied'] if args.box or args.mirror or args.vitpose or args.transfer else [p for p in record['native'] if p['person_score']>=.8]
            persons.append([np.array(p['keypoints']) for p in people])
        if tick==0:
            left,right,last=[intersect(cams,p) for p in np.array(anchors[take]).transpose(1,0,2)]
            axis=direction(left,right);last_tick=0
            continue
        control=[];context=[]
        if all(len(ps)==1 for ps in persons):
            for sides in product((0,1),repeat=2):
                # A side specifies which detector limb represents the true right in this view.
                joints=[]
                for base,other in [(9,False),(7,False),(5,False),(5,True),(11,False),(11,True)]:
                    pixels=np.array([ps[0][base+(1-side if other else side)] for ps,side in zip(persons,sides)])
                    joints.append(geometry(cams,centers,pixels))
                if joints[0] is None or joints[0][1]>2:continue
                xyz=joints[0][0]
                if tick-last_tick<=50:control.append((np.linalg.norm(xyz-last),xyz,sides))
                if any(j is None for j in joints):continue
                wrist,elbow,rs,ls,rh,lh=[j[0] for j in joints]
                if min(direction(ls,rs)@axis,direction(lh,rh)@axis)<=.5:continue
                err=[j[1] for j in joints]
                if np.median(err)<=3:context.append((np.mean(np.minimum(err,10)),xyz,sides))
        for method,options in [('wrist',control),('arm_torso',context)]:
            options.sort(key=lambda option:option[0])
            selected=None
            if options:
                cost,point,sides=options[0]
                margin=.10 if method=='wrist' else 1.
                if (len(options)==1 or options[1][0]-cost>=margin) and (method!='wrist' or cost<=2*(tick-last_tick)/50):
                    selected=point.tolist()
                    if method=='wrist':last=point;last_tick=tick
            output.append(dict(take=take,appearance=app,tick=tick,method=method,world_m=selected,
                               candidates=[dict(cost=c,world_m=p.tolist(),sides=s) for c,p,s in options]))
(output_dir/'frozen.json').write_text(json.dumps(output,indent=1)+'\n')
