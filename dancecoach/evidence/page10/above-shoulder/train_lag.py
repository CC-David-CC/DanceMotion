"""Train a stale-companion correction and stress-test the frozen models on saved observations."""
import json
import numpy as np
from fit_view_height import here,rows,training,clearance,standing,fit,predict,read,digest,source_hash

single=np.load(here/'single-view-height.npz')
paired=np.load(here/'paired-view-height.npz')
def sequences(folder):
    inputs={key:v['single'] for key,v in rows(folder)}
    for clip,view,side in sorted({(c,v,s) for c,v,t,s in inputs}):
        capture=folder/clip/'capture'
        scene=read(capture/'scene.json')
        times=[s['time_s'] for s in scene['shots'] if s['view']==view]
        other='orbit' if view=='front' else 'front'
        yield clip,view,side,capture,scene,times,[inputs[clip,view,t,side] for t in range(len(times))],[
            inputs[clip,other,t,side] for t in range(len(times))]

X,Y,G=[],[],[]
for clip,view,side,capture,scene,times,primary,other in sequences(training):
    seed=scene['source']['seed']
    group=source_hash((clearance/f'clearance-{seed}' if clip.startswith('clearance') else training/f'raise-training-{seed}')/'motion.npz')
    arm=np.load(capture/(view+'-targets.npy'))[:,0][:,[16+side,18+side,20+side]]
    height=(arm[:,0,1]-arm[:,2,1])/np.linalg.norm(np.diff(arm,axis=1),axis=2).sum(1)
    for t,x in enumerate(primary):
        for lag in range(1,min(t,4)+1):
            if x is None or other[t-lag] is None:continue
            X.append(x+other[t-lag]+[times[t]-times[t-lag]])
            Y.append(height[t]);G.append(group)
x,y,g=map(np.array,(X,Y,G))
options=[]
for quadratic in (False,True):
    for penalty in (.001,.01,.1,1):
        losses=[]
        for held in np.unique(g):
            train=g!=held
            model=fit(x[train],y[train],g[train],quadratic,penalty)
            losses.append(np.abs(predict(model,x[~train])-y[~train]).mean())
        options.append((np.mean(losses),quadratic,penalty))
mae,quad,penalty=min(options)
path=here/'lag-view-height.npz'
np.savez(path,**fit(x,y,g,quad,penalty),penalty=penalty,source_hashes=np.unique(g))
model=np.load(path)
folders=[standing/'proportion-transfer-bank'/k for k in ('camera-test','camera-test-wider','camera-test-rotated')]
folders += [clearance/k for k in ('body-transfer','body-transfer-retry','body-fov')]
records=[]
rng=np.random.default_rng(2281)
for folder in folders:
    schedules={}
    for clip,view,side,capture,scene,times,primary,other in sequences(folder):
        key=(clip,view)
        if key not in schedules:
            # Same dropped companion exposures for both arms and all lag conditions.
            schedules[key]=rng.random(len(times))<.05
        dropped=schedules[key]
        for lag in range(5):
            stream=[]
            for t,a in enumerate(primary):
                j=t-lag
                b=other[j] if j>=0 and not dropped[j] else None
                fallback=predict(single,a)
                baseline=predict(paired,a+b) if a is not None and b is not None else fallback
                estimate=predict(model,a+b+[times[t]-times[j]]) if lag and a is not None and b is not None else baseline
                # Once the companion for this capture time arrives, revise the same primary frame.
                # A dropped sample keeps the immediate single-view estimate.
                aligned=predict(paired,a+other[t]) if a is not None and other[t] is not None and not dropped[t] else fallback
                stream.append([fallback,baseline,estimate,aligned])
            records.append(dict(layout=folder.name,clip=clip,view=view,side=side,lag=lag,times=times,
                                dropped_ticks=np.flatnonzero(dropped).tolist(),predicted=stream))
freeze=here/'lag-view-predictions.json'
freeze.write_text(json.dumps(records,separators=(',',':'))+'\n')
reference={(r['layout'],r['clip'],r['view'],r['side']):set(r['reference']) for r in
           read(here/'view-transfer-results.json')['results'] if r['method']=='single'}
scores={}
for row in read(freeze):
    truth=reference[tuple(row[k] for k in ('layout','clip','view','side'))]
    for m,name in enumerate(('single','unaligned_pair','lag_trained','aligned_after_arrival')):
        spans=[]
        for t,values in enumerate(row['predicted']):
            if values[m] is None or values[m]<=0:continue
            if not spans or spans[-1][-1]!=t-1 or row['times'][t]-row['times'][t-1]>.400001:spans.append([])
            spans[-1].append(t)
        span=set(max((s for s in spans if len(s)>=3),key=lambda s:round(row['times'][s[-1]]-row['times'][s[0]],6),default=[]))
        group=scores.setdefault((row['lag'],name),[[],0])
        if truth:group[0].append(len(span&truth)/len(span|truth))
        elif span:group[1]+=1
summary=[dict(lag=k[0],method=k[1],mean_iou=np.mean(v[0]),raised_series=len(v[0]),false_intervals=v[1]) for k,v in scores.items()]
report=dict(training_rows=len(y),training_motion_count=len(np.unique(g)),cross_validation_mae=mae,quadratic=quad,
            penalty=penalty,weights_sha256=digest(path),predictions_sha256=digest(freeze),drop_probability=.05,
            dropout_seed=2281,results=summary)
(here/'lag-view-results.json').write_text(json.dumps(report,indent=2)+'\n')
for r in sorted(summary,key=lambda s:(s['lag'],s['method'])):print(r['lag'],r['method'],round(r['mean_iou'],3),r['false_intervals'])
