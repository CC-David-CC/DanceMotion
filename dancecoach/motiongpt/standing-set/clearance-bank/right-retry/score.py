"""Transfer both unchanged two-view regressors to a separate right-arm motion pair."""
import json
import sys
from pathlib import Path

import numpy as np

here=Path(__file__).resolve().parent
bank=here.parent
sys.path.insert(0,str(bank.parent/'proportion-transfer-bank'))
from learn_elevation import inputs,source_hash,bundle,estimate_height,digest,read
from fit_grouped_elevation import weights_file,predict

source=[bank.parent/'raise-right',bank/'reserved-raises/reserved-2611253102']
source_ids={source_hash(path/'motion.npz') for path in source}
earlier=read(bank/'body-transfer/grouped-retry-observations.json')
earlier_ids={h for clips in earlier['source_hashes'].values() for h in clips.values()}
assert len(source_ids)==2 and not source_ids.intersection(earlier_ids)
frozen={}
layouts={'original':bank/'reserved-raises/original-rig','rotated':bank/'reserved-raises'}
models={'earlier':(bundle,estimate_height),'grouped':(weights_file,predict)}
for name,(weights,estimate) in models.items():
    with np.load(weights) as model:
        assert not source_ids.intersection(model['source_hashes'])
        for layout,other in layouts.items():
            assert read(here/'vitpose-native.json')['model_hashes']==read(other/'vitpose-native.json')['model_hashes']
            for take,folder,clip in [('original',here,layout),('retry',other,'reserved-2611253102')]:
                for (label,tick,side),x in inputs(folder):
                    if label!=clip:
                        continue
                    key='/'.join([name,layout,take,['left','right'][side]])
                    rows=frozen.setdefault(key,[])
                    assert tick==len(rows)
                    rows.append(estimate(model,x))
assert len(frozen)==16 and all(len(rows)==12 for rows in frozen.values())
(here/'frozen-estimates.json').write_text(json.dumps(frozen,indent=2)+'\n')
results=[]
for layout,other in layouts.items():
    for side in ('right','left'):
        i=int(side=='right')
        peaks=[]
        for take,cap in [('original',here/layout/'capture'),('retry',other/'reserved-2611253102/capture')]:
            with np.load(cap/'mesh.npz') as saved:
                arm=saved['xyz'][:,0,[16+i,18+i,20+i]]
            actual=(arm[:,2,2]-arm[:,0,2])/np.linalg.norm(np.diff(arm,axis=1),axis=2).sum(1)
            peak={'world':float(max(actual))}
            for name in models:
                valid=[v for v in frozen['/'.join([name,layout,take,side])] if v is not None]
                peak[name]=max(valid,default=None)
                peak[name+'_samples']=len(valid)
            peaks.append(peak)
        a,b=peaks
        change={k:b[k]-a[k] if a[k] is not None and b[k] is not None else None for k in ('world',*models)}
        results.append(dict(layout=layout,side=side,original=a,retry=b,change=change))
trajectory='standing-controller-50hz-d450-world-arms2x'
rigs=[read(s/trajectory/'report.json')['rig_sha256'] for s in source]
assert len(set(rigs))==1
report=dict(unit='World vertical wrist height above shoulder in physical arm lengths.',
            source_hashes=[source_hash(s/'motion.npz') for s in source],rig_sha256=rigs[0],
            weights_sha256={k:digest(path) for k,(path,_) in models.items()},comparisons=results)
(here/'results.json').write_text(json.dumps(report,indent=2)+'\n')
for row in results:
    print(row['layout'],row['side'],row['change'],row['original']['grouped_samples'],row['retry']['grouped_samples'])
