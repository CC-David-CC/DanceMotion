"""Evaluate frozen height models across body, focal length and camera layout changes."""
import json
import numpy as np
from fit_view_height import here,standing,rows,read,digest,predict,training

folders=[standing/'proportion-transfer-bank'/k for k in ('camera-test','camera-test-wider','camera-test-rotated')]
folders.extend(standing/'clearance-bank'/k for k in ('body-transfer','body-transfer-retry','body-fov'))
settings=read(here/'corrected-duration-results.json')['training']
model_hashes=read(training/'vitpose-native.json')['model_hashes']
models={}
for key,s in settings.items():
    file=here/(key+'-view-height.npz')
    assert digest(file)==s['weights_sha256']
    models[key]=np.load(file)
records=[]
for folder in folders:
    assert read(folder/'vitpose-native.json')['model_hashes']==model_hashes
    for (clip,view,tick,side),xs in rows(folder):
        raw=xs['single']
        records.append(dict(layout=folder.name,clip=clip,view=view,tick=tick,side=side,
                            raw=raw[0] if raw is not None else None,
                            **{m:predict(model,xs[m]) for m,model in models.items()}))
frozen=here/'view-transfer-predictions.json'
frozen.write_text(json.dumps(records,separators=(',',':'))+'\n')

def longest(values,times):
    spans=[]
    for i,v in enumerate(values):
        if v is None or v<=0:continue
        if not spans or spans[-1][-1]!=i-1 or times[i]-times[i-1]>.400001:spans.append([])
        spans[-1].append(i)
    return max((s for s in spans if len(s)>=3),key=lambda s:round(times[s[-1]]-times[s[0]],6),default=[])

records=read(frozen)
results=[]
for folder in folders:
    local=[r for r in records if r['layout']==folder.name]
    for clip,view,side in sorted({(r['clip'],r['view'],r['side']) for r in local}):
        subset=[r for r in local if (r['clip'],r['view'],r['side'])==(clip,view,side)]
        capture=folder/clip/'capture'
        scene=read(capture/'scene.json')
        times=[s['time_s'] for s in scene['shots'] if s['view']==view]
        assert list(range(len(times)))==[r['tick'] for r in subset]
        arm=np.load(capture/(view+'-targets.npy'))[:,0]
        truth=longest(arm[:,16+side,1]-arm[:,20+side,1],times)
        for method in ('raw','single','paired'):
            span=longest([r[method] for r in subset],times)
            union=set(truth)|set(span)
            results.append(dict(layout=folder.name,clip=clip,view=view,side=side,method=method,
                                reference=truth,predicted=span,
                                iou=len(set(truth)&set(span))/len(union) if union else None))
summary={}
for method in ('raw','single','paired'):
    seq=[r for r in results if r['method']==method]
    pos=[r for r in seq if r['reference']]
    summary[method]=dict(series=len(seq),reference_intervals=len(pos),
        overlap=sum(r['iou']>0 for r in pos),mean_iou=float(np.mean([r['iou'] for r in pos])),
        false_intervals=sum(bool(r['predicted']) and not bool(r['reference']) for r in seq))
print(summary)
(here/'view-transfer-results.json').write_text(json.dumps(dict(summary=summary,frozen_sha256=digest(frozen),
        weights={m:s['weights_sha256'] for m,s in settings.items()},results=results),indent=2)+'\n')
