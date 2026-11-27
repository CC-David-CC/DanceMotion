"""Inspect sampled peak changes that persist over consecutive observations in each clip."""
from pathlib import Path
import json
import numpy as np

here = Path(__file__).resolve().parent
estimates = json.loads((here/'frozen-estimates.json').read_text())


def sustained(values,times,n):
    windows = [(min(values[start:start+n]), start) for start in range(len(values)-n+1)
               if all(x is not None for x in values[start:start+n])]
    if not windows:
        return None
    level,start = max(windows,key=lambda pair:pair[0])
    return dict(level=level,ticks=[start,start+n-1],interval_s=[times[start],times[start+n-1]])


rows=[]
traces=[]
for layout,retry in [('original',here.parent/'reserved-raises/original-rig'),('rotated',here.parent/'reserved-raises')]:
    for side,offset in [('left',0),('right',1)]:
        takes=[]
        for take,folder in [('original',here/layout),('retry',retry/'reserved-2611253102')]:
            cap=folder/'capture'
            times=[s['time_s'] for s in json.loads((cap/'scene.json').read_text())['shots'] if s['view']=='front']
            with np.load(cap/'mesh.npz') as data:
                arm=data['xyz'][:,0,[16+offset,18+offset,20+offset]]
            actual=(arm[:,2,2]-arm[:,0,2])/np.linalg.norm(np.diff(arm,axis=1),axis=2).sum(1)
            trace=dict(times=times,world=actual.tolist(),model=estimates[f'grouped/{layout}/{take}/{side}'])
            assert len(times)==len(actual)==len(trace['model'])==12 and np.all(np.diff(times)>0)
            traces.append(dict(layout=layout,side=side,take=take,**trace))
            trace['world_at_measured_samples']=[v if m is not None else None for v,m in zip(trace['world'],trace['model'],strict=True)]
            takes.append(trace)
        for n in (1,2,3):
            result=dict(layout=layout,side=side,consecutive_samples=n)
            for key in ('world','world_at_measured_samples','model'):
                a,b=[sustained(t[key],t['times'],n) for t in takes]
                result[key]=dict(original=a,retry=b,change=b['level']-a['level'] if a and b else None)
            rows.append(result)
            print(layout,side,n,round(result['world']['change'],3),round(result['model']['change'],3),result['model']['retry']['interval_s'])
(here/'peak-support.json').write_text(json.dumps(dict(unit='Physical arm lengths vertically above same-side shoulder',
    method='Highest minimum across N consecutive measured samples. Missing values invalidate the window. Times belong to each individual take.',
    comparisons=rows,traces=traces),indent=2)+'\n')
