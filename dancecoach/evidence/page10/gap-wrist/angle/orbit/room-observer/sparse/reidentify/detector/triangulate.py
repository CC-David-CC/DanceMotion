from pathlib import Path
import hashlib,json,sys
import numpy as np

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[8]/'motiongpt/ensemble-pilot'))
from pair_views import intersect

def wrist(record,method,index=10):
    people=[p for p in record['native'] if p['person_score']>=.8]
    if len(people)!=1:return None
    xy=np.array(people[0]['keypoints'][index])
    if not ((xy>=0)&(xy<320)).all():return None
    if method=='flip':
        people=[p for p in record['flip'] if p['person_score']>=.8]
        if len(people)!=1:return None
        x,y=people[0]['keypoints'][9]
        other=np.array([319-x,y])
        if not ((other>=0)&(other<320)).all() or np.linalg.norm(xy-other)>4:return None
        xy=(xy+other)/2
    return xy

path=here/'detections.json'
rows=json.loads(path.read_text())['rows']
result=[]
for take in sorted({r['take'] for r in rows}):
    rig=json.loads((here.parents[3]/take/'cameras.json').read_text())
    for appearance in ('room','green'):
        last=None
        last_tick=None
        for t in range(0,len(rig['time_s']),10):
            views=[];cams=[];centers=[]
            for name in ('front','oblique'):
                rec=next(r for r in rows if (r['take'],r['appearance'],r['tick'],r['view'])==(take,appearance,t,name))
                jpeg=here.parents[2]/take/appearance/name/f'frame-{t+1:04d}.jpg'
                assert hashlib.sha256(jpeg.read_bytes()).hexdigest()==rec['sha256']
                views.append(rec)
                cam=rig['views'][name];ext=np.array(cam['world_to_camera'])
                if ext.ndim==3:ext=ext[t]
                m=np.array(cam['projection'])@ext
                cams.append(np.stack([(m[0]+m[3])*160,(m[3]-m[1])*160,m[3]]))
                centers.append(np.linalg.inv(ext)[:3,3])
            if t==0:
                taps=json.loads((here.parent/'anchors.json').read_text())[take]
                last=intersect(cams,taps)
                last_tick=0
            candidates=[]
            if last is not None and 0<t-last_tick<=50:
                for ia in (9,10):
                    for ib in (9,10):
                        pair=[wrist(views[0],'native',ia),wrist(views[1],'native',ib)]
                        if any(p is None for p in pair):continue
                        point=intersect(cams,pair)
                        if point is None:continue
                        a,b=point-np.array(centers)
                        if np.degrees(np.arctan2(np.linalg.norm(np.cross(a,b)),a@b))<1:continue
                        pr=[c@np.r_[point,1] for c in cams]
                        residual=max(float(np.linalg.norm(q[:2]/q[2]-p)) for q,p in zip(pr,pair))
                        if residual<=2:candidates.append((float(np.linalg.norm(point-last)),point,[ia,ib]))
            candidates.sort(key=lambda c:c[0])
            pick=None
            if candidates and candidates[0][0]<=2*(t-last_tick)/50:
                if len(candidates)==1 or candidates[1][0]-candidates[0][0]>=.10:
                    _,last,pick=candidates[0]
                    last_tick=t
            result.append(dict(take=take,appearance=appearance,tick=t,method='association',chosen_indices=pick,
                               world_m=last.tolist() if pick else None,reference_tick=last_tick))
            for method in ('native','flip'):
                pixels=[wrist(r,method) for r in views]
                xyz=intersect(cams,pixels) if all(p is not None for p in pixels) else None
                error=None
                if xyz is not None:
                    a,b=xyz-np.array(centers)
                    pr=[c@np.r_[xyz,1] for c in cams]
                    error=max(float(np.linalg.norm(q[:2]/q[2]-p)) for q,p in zip(pr,pixels))
                    if min(q[2] for q in pr)<=0 or np.degrees(np.arctan2(np.linalg.norm(np.cross(a,b)),a@b))<1 or error>2:xyz=None
                result.append(dict(take=take,appearance=appearance,tick=t,method=method,
                                   xy=[None if p is None else p.tolist() for p in pixels],
                                   world_m=None if xyz is None else xyz.tolist(),reprojection_px=error))
(here/'frozen.json').write_text(json.dumps(dict(detections_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),rows=result),indent=1)+'\n')
