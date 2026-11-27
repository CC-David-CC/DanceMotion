"""Score frozen delivery decisions against wrist position at the primary image's capture time."""
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import sys
import numpy as np
here=Path(__file__).resolve().parent
page=here.parent
root=page.parents[1]
orbit=page/'gap-wrist/angle/orbit'
base=orbit/'wrist-heatmap/mixed'
sys.path.insert(0,str(root/'motiongpt/ensemble-pilot'))
from pair_views import intersect

schedules=json.loads((here/'schedules.json').read_text())
by_case=defaultdict(list)
for seq in sorted({s['seq'] for s in schedules}):
    camera=json.loads((orbit/seq/'cameras.json').read_text())
    trial=camera.get('trial','motiongpt/standing-set/held-out-raises/raise-right/standing-controller-50hz-d450-world-arms2x')
    joint=20 if seq.startswith('left') else 21
    with np.load(root/trial/'motion.npz') as d:
        world=d['positions_y_up'][:,joint][:,[0,2,1]]*[1,-1,1]
    matrices=[]
    for view in ('front','oblique'):
        cam=camera['views'][view]
        mat=np.array(cam['projection'])@cam['world_to_camera']
        if mat.ndim==2:mat=np.broadcast_to(mat,(len(world),4,4))
        matrices.append(np.stack([(mat[:,0]+mat[:,3])*160,(mat[:,3]-mat[:,1])*160,mat[:,3]],axis=1))
    exact=[]
    for m in matrices:
        q=(m@np.c_[world,np.ones(len(world))][:,:,None])[:,:,0]
        exact.append(q[:,:2]/q[:,2,None])
    for shirt in ('blue','green'):
        def load(branch):
            with np.load(branch/f'pred-{seq}-{shirt}.npz') as p:return p['xy'][:,:,4 if joint==20 else 5].astype(float)
        x,y=load(base),load(base/'mirrored')
        positions=(x+y)*.5
        usable=np.linalg.norm(x-y,axis=2)<=4
        @lru_cache(None)
        def measure(a,b,oracle):
            if not oracle and not (usable[0,a] and usable[1,b]):return None
            points=exact if oracle else positions
            xyz=intersect([matrices[0][a],matrices[1][b]],[points[0][a],points[1][b]])
            return None if xyz is None else 100*np.linalg.norm(xyz-world[a])
        for s in schedules:
            if s['seq']!=seq:continue
            for j,method in enumerate(('arrival','latest-primary','aligned'),1):
                ids=set();errors=[];control=[];gaps=[];ages=[]
                for row in s['pairs']:
                    now=row[0];pair=row[j]
                    if pair is None:continue
                    a,b=pair
                    assert a<=now and b<=now
                    if abs(a-b)*20+4>250:continue
                    gaps.append(abs(a-b)*20);ages.append((now-min(a,b))*20)
                    ce=measure(a,b,True)
                    if ce is not None:control.append(ce)
                    error=measure(a,b,False)
                    if error is not None:
                        errors.append(error);ids.add(a)
                by_case[f'{seq}/{shirt}/{s["stride"]}/{s["offset"]}/{method}'].append(dict(
                    delayed=s['delayed'],repeat=s['repeat'],queries=len(s['pairs']),errors_cm=errors,distinct_primary=len(ids),
                    exact_errors_cm=control,sampling_gap_ms=gaps,evidence_age_ms=ages))
(here/'scored.json').write_text(json.dumps(by_case,separators=(',',':'))+'\n')
def summarize(rows):
    out=dict(queries=sum(r['queries'] for r in rows),distinct_primary=sum(r['distinct_primary'] for r in rows))
    for key in ('errors_cm','exact_errors_cm','sampling_gap_ms','evidence_age_ms'):
        values=np.array([v for r in rows for v in r[key]])
        out[key]=dict(n=len(values),mean=float(values.mean()),p95=float(np.percentile(values,95)))
        if key=='errors_cm':out['within_10_cm']=int((values<=10).sum())
    return out
summary={k:summarize(v) for k,v in by_case.items()}
(here/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
for stride,offset in [(1,0),(10,0),(10,4)]:
    for method in ('arrival','latest-primary','aligned'):
        t=summarize([r for k,rows in by_case.items() if k.endswith(f'/{stride}/{offset}/{method}') for r in rows])
        print(stride,offset,method,t['queries'],t['distinct_primary'],t['within_10_cm'],*[round(t[k]['mean'],2) for k in ('errors_cm','exact_errors_cm','sampling_gap_ms','evidence_age_ms')])
