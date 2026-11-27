"""Does reprojection agreement protect a live wrist estimate when one view is late?"""
import json
from pathlib import Path

import numpy as np

here=Path(__file__).resolve().parent
out=here/'stereo-delivery'

def read(path):
    return json.loads(path.read_text())

records=read(out/'rgb-frozen.json')
inputs={}
for window in ('timing','descent'):
    folder=here.parent/window
    manifest=read(folder/'images.json')
    predictions=read(folder/'vitpose-predictions.json')['rows']
    shots={}
    for clip in sorted({m['clip'] for m in manifest.values()}):
        for shot in read(folder/clip/'capture/scene.json')['shots']:
            shots[clip,shot['view'],shot['tick']]=shot
    for key,m in manifest.items():
        shot=shots[m['clip'],m['view'],m['tick']]
        matrix=np.asarray(shot['K'])@np.asarray(shot['world_to_camera_cv'])[:3]
        people=predictions[key]
        pose=people[0] if len(people)==1 else {}
        inputs[window,m['clip'],m['view'],shot['source_tick']]=matrix,pose

decisions=[]
for r in records:
    if r['policy'] not in ('matched','latest'):continue
    point=r['xyz']
    errors=[]
    if point is not None:
        for view,tick in [('front',r['anchor']),('orbit',r['latest_orbit'])]:
            matrix,pose=inputs[r['window'],r['clip'],view,tick]
            q=matrix@np.r_[point,1.]
            if q[2]<=0:break
            errors.append(float(np.linalg.norm(q[:2]/q[2]-pose[r['side']+'_wrist'])))
    residual=max(errors) if len(errors)==2 else None
    decisions.append(dict(r,max_reprojection_px=residual,accepted=residual is not None and residual<=3))
path=out/'reprojection-decisions.json'
path.write_text(json.dumps(decisions,separators=(',',':'))+'\n')
decisions=read(path)
truth={}
for clip in sorted({r['clip'] for r in decisions}):
    with np.load(here.parent/clip/'standing-controller-50hz-d450-world-arms2x/motion.npz') as motion:
        np.testing.assert_allclose(np.diff(motion['time_s']),.02,atol=1e-6)
        truth[clip]=motion['positions_y_up'][:,:,[0,2,1]]*[1,-1,1]

summary=[]
for lag in range(5):
    for method in ('latest','matched'):
        group=[r for r in decisions if r['lag']==lag and r['policy']==method]
        accepted=[r for r in group if r['accepted']]
        result=dict(lag=lag,policy=method,total=len(group),accepted=len(accepted))
        for instant in ('now','anchor'):
            samples=[]
            for r in accepted:
                expected=truth[r['clip']][r[instant],20+int(r['side']=='right')]
                samples.append(float(100*np.linalg.norm(expected-r['xyz'])))
            if samples:
                i=int(np.argmax(samples))
                worst=accepted[i]
                result[instant]=dict(median_cm=float(np.median(samples)),over_10cm=sum(e>10 for e in samples),
                    max_cm=samples[i],worst={k:worst[k] for k in ('clip','side','window','now','anchor','latest_orbit','max_reprojection_px')})
        summary.append(result)
(out/'reprojection-scores.json').write_text(json.dumps(summary,indent=2)+'\n')
for r in summary:
    print(r['lag'],r['policy'],r['accepted'],r['total'],r.get('now',{}).get('over_10cm'),r.get('now',{}).get('max_cm'))

def key(r):
    return r['window'],r['clip'],r['now']

synchronous={key(r):r for r in decisions if r['lag']==0 and r['policy']=='latest'}
paired=[]
for lag in range(1,5):
    comparisons=[]
    for r in decisions:
        if r['lag']!=lag or r['policy']!='latest' or not r['accepted']:continue
        original=synchronous[key(r)]
        if not original['accepted']:continue
        expected=truth[r['clip']][r['now'],20+int(r['side']=='right')]
        def error(row):
            return float(100*np.linalg.norm(expected-row['xyz']))
        comparisons.append(dict(clip=r['clip'],window=r['window'],tick=r['now'],orbit_tick=r['latest_orbit'],
            residual_px=r['max_reprojection_px'],sync_cm=error(original),delayed_cm=error(r),
            added_error_cm=error(r)-error(original)))
    paired.append(dict(lag=lag,count=len(comparisons),worst_added=max(comparisons,key=lambda c:c['added_error_cm']),
                       median_added_cm=float(np.median([c['added_error_cm'] for c in comparisons]))))
(out/'reprojection-paired.json').write_text(json.dumps(paired,indent=2)+'\n')
print(paired[-1])
