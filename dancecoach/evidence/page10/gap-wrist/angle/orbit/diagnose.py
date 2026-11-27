"""After scoring, replace one recorded pixel with its true projection to isolate failure modes."""
import json
import sys
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
root=here.parents[4]
sys.path.insert(0,str(root/'motiongpt/ensemble-pilot'))
from pair_views import intersect

report={}
for seed in (420,451):
    motion=root/f'motiongpt/standing-set/candidates/right-wave-261125{seed}/standing-controller-50hz-d450/motion.npz'
    with np.load(motion) as m:
        world=m['positions_y_up'][:,21][:,[0,2,1]]*[1,-1,1]
    cameras=json.loads((here/str(seed)/'cameras.json').read_text())['views']
    projection=[]
    for view in ('front','oblique'):
        c=cameras[view]
        matrix=np.array(c['projection'])@c['world_to_camera']
        if matrix.ndim==2:matrix=np.broadcast_to(matrix,(len(world),4,4))
        projection.append(np.stack([(matrix[:,0]+matrix[:,3])*160,(matrix[:,3]-matrix[:,1])*160,matrix[:,3]],axis=1))
    for shirt in ('blue','green'):
        rows=json.loads((here/str(seed)/shirt/'scored.json').read_text())
        for rule in ('raw','1px-5cm'):
            group=[r for r in rows if r['method']=='kernel' and rule in r['accepted']]
            for source in ('observed','exact front','exact orbit','both exact'):
                errors=[];invalid=0
                for row in group:
                    i=row['tick']
                    cams=[p[i] for p in projection]
                    points=np.array(row['pixels'])
                    for j,v in enumerate(('exact front','exact orbit')):
                        q=cams[j]@np.r_[world[i],1.]
                        assert q[2]>0
                        if source in (v,'both exact'):points[j]=q[:2]/q[2]
                    predicted=intersect(cams,points)
                    if predicted is None:invalid+=1
                    else:errors.append(100*np.linalg.norm(predicted-world[i]))
                if source=='both exact' and errors:assert not invalid and max(errors)<.001
                report[f'{seed}/{shirt}/{rule}/{source}']=dict(ticks=len(group),invalid=invalid,within_10cm=int(np.sum(np.array(errors)<=10)),
                    median_cm=float(np.median(errors)) if errors else None,p95_cm=float(np.percentile(errors,95)) if errors else None)
(here/'oracle.json').write_text(json.dumps(report,indent=2)+'\n')
for k,v in report.items():
    if '/blue/raw/' in k:print(k,v)
