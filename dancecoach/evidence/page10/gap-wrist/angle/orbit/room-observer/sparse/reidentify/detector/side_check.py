"""Evaluate left/right attribution after freezing named-right predictions."""
from pathlib import Path
import hashlib,json
import numpy as np

here=Path(__file__).resolve().parent
rows=json.loads((here/'frozen.json').read_text())['rows']
cohorts=json.loads((here.parent/'cotracker-scores.json').read_text())
results={}
for take in cohorts:
    rig=json.loads((here.parents[3]/take/'cameras.json').read_text())
    motion=here.parents[8]/rig['trial']/'motion.npz'
    assert hashlib.sha256(motion.read_bytes()).hexdigest()==rig['motion_sha256']
    wrists=np.load(motion)['positions_y_up'][:,20:22][:,:,[0,2,1]]*[1,-1,1]
    for app in ('room','green'):
        subset=[r for r in rows if (r['take'],r['appearance'],r['method'])==(take,app,'native') and r['tick']>0]
        per_view={}
        for i,name in enumerate(('front','oblique')):
            cam=rig['views'][name]
            distances=[]
            for row in subset:
                if row['xy'][i] is None:continue
                t=row['tick']
                ext=np.array(cam['world_to_camera'])
                matrix=np.array(cam['projection'])@(ext if ext.ndim==2 else ext[t])
                clip=np.c_[wrists[t],np.ones(2)]@matrix.T
                xy=(clip[:,:2]/clip[:,3:]+[1,-1])*[160,-160]
                distances.append(np.linalg.norm(xy-row['xy'][i],axis=1))
            per_view[name]={'reported':len(distances),'closer_to_left':sum(int(l<r) for l,r in distances)}
        interruptions=[]
        for row in subset:
            t=row['tick']
            if t not in cohorts[take]['interruptions'] or row['world_m'] is None:continue
            l,r=np.linalg.norm(wrists[t]-row['world_m'],axis=1)*100
            interruptions.append(dict(tick=t,left_error_cm=l,right_error_cm=r))
        results[f'{take}/{app}']=dict(views=per_view,interruptions=interruptions)
(here/'side-diagnostic.json').write_text(json.dumps(results,indent=2)+'\n')
print(json.dumps(results,indent=2))
