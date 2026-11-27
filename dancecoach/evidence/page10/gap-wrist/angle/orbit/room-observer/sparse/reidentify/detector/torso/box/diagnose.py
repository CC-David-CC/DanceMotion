"""Post-score upper bound: could *any* stereo pairing of the two detector wrists recover the target?"""
import json,hashlib,sys
from pathlib import Path
from itertools import product
import numpy as np

here=Path(__file__).resolve().parent
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--vitpose',action='store_true')
folder=here/'vitpose' if parser.parse_args().vitpose else here
coach=here.parents[10]
sys.path.insert(0,str(coach/'motiongpt/ensemble-pilot'))
from pair_views import intersect

rig=json.loads((here.parents[5]/'open713large/cameras.json').read_text())
motion=coach/rig['trial']/'motion.npz'
assert hashlib.sha256(motion.read_bytes()).hexdigest()==rig['motion_sha256']
joints=np.load(motion)['positions_y_up'][:,21][:,[0,2,1]]*[1,-1,1]
src=json.loads((folder/'detections.json').read_text())['rows']
scores={}
for app in ['blue','green']:
    rows=[]
    for tick in range(10,len(joints),10):
        cams=[];points=[];centers=[];visible=[]
        for view in ('front','oblique'):
            cam=rig['views'][view];ext=np.asarray(cam['world_to_camera'])
            ext=ext[tick] if ext.ndim==3 else ext;m=np.asarray(cam['projection'])@ext
            cams.append(np.stack([(m[3]+m[0])*160,(m[3]-m[1])*160,m[3]]));centers.append(np.linalg.inv(ext)[:3,3])
            r=next(r for r in src if (r['appearance'],r['tick'],r['view'])==(app,tick,view))
            point=cams[-1]@np.r_[joints[tick],1];pt=point[:2]/point[2]
            b=r['supplied'][0]['box'] if r['supplied'] else None
            visible.append(bool(b and b[0]<=pt[0]<b[2] and b[1]<=pt[1]<b[3]))
            points.append(np.array(r['supplied'][0]['keypoints'])[9:11] if b else [])
        errors=[];passed=[]
        for xy in product(*points):
            xyz=intersect(cams,xy)
            if xyz is None:continue
            error=float(100*np.linalg.norm(xyz-joints[tick]))
            errors.append(error)
            a,b=xyz-centers
            if np.degrees(np.arctan2(np.linalg.norm(np.cross(a,b)),a@b))<1:continue
            q=[m@np.r_[xyz,1] for m in cams]
            if max(np.linalg.norm(p[:2]/p[2]-u) for p,u in zip(q,xy))<=2:passed.append(error)
        rows.append(dict(tick=tick,inside=visible,best_cm=min(errors,default=None),best_geometry_cm=min(passed,default=None)))
    summary=dict(inside_both=sum(all(r['inside']) for r in rows),
                 possible=sum(r['best_cm'] is not None and r['best_cm']<=10 for r in rows),
                 possible_after_gate=sum(r['best_geometry_cm'] is not None and r['best_geometry_cm']<=10 for r in rows))
    print(app,summary)
    scores[app]=dict(summary=summary,rows=rows)
(folder/'diagnostic.json').write_text(json.dumps(scores,indent=2)+'\n')
