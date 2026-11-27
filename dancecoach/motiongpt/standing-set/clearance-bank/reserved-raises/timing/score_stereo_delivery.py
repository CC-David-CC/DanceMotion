"""Replay delayed orbit wrist detections and separate pairing error from landmark error."""
from pathlib import Path
from collections import defaultdict
import json
import sys
import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[3]/'ensemble-pilot'))
from triangulation import triangulate

def read(path):
    return json.loads(path.read_text())

def reconstruct(cams,front,orbit):
    if front is None or orbit is None:
        return None
    point=triangulate([(cams[0],front),(cams[1],orbit)])
    return None if point is None else point.tolist()

def run(source):
    records=[]
    for window in ('timing','descent'):
        folder=here.parent/window
        manifest=read(folder/'images.json')
        poses=read(folder/'vitpose-predictions.json')['rows'] if source=='rgb' else {}
        clips=sorted({m['clip'] for m in manifest.values()})
        for clip in clips:
            # Side specified by the test prompt, independent of pixel/trajectory accuracy.
            side=next(r['side'] for r in read(here.parent/'protocol.json') if clip.endswith(str(r['seed'])))
            joint=20+int(side=='right')
            capture=folder/clip/'capture'
            shots=read(capture/'scene.json')['shots']
            points={}
            cameras={}
            for view in ('front','orbit'):
                images={m['tick']:k for k,m in manifest.items() if m['clip']==clip and m['view']==view}
                truth=np.load(capture/(view+'-targets.npy')) if source=='projected' else None
                for shot in (s for s in shots if s['view']==view):
                    tick=shot['tick']
                    at=shot['source_tick']
                    cameras[view,at]=np.asarray(shot['K'])@np.array(shot['world_to_camera_cv'])[:3]
                    if source=='projected':
                        point=truth[tick,0,joint]
                    else:
                        people=poses[images[tick]]
                        point=people[0].get(side+'_wrist') if len(people)==1 else None
                    points[view,at]=np.array(point) if point is not None else None
            times=sorted(t for v,t in points if v=='front')
            assert times==list(range(times[0],times[0]+32))
            for lag in range(5):
                drop=times[14] if lag else None
                for now in times[6:]:
                    available=[t for t in times if t<=now-lag and t!=drop]
                    prev,late=available[-2:]
                    a,b=points['orbit',prev],points['orbit',late]
                    predicted=b+(b-a)*((now-late)/(late-prev)) if a is not None and b is not None else None
                    recent=available[-4:]
                    velocities=[(points['orbit',j]-points['orbit',i])/(j-i)
                                for i,j in zip(recent,recent[1:]) if points['orbit',i] is not None and points['orbit',j] is not None]
                    robust=b
                    if b is not None and len(velocities)==3:
                        robust=b+(now-late)*np.median(velocities,axis=0)
                    assert np.array_equal(cameras['orbit',now],cameras['orbit',late])
                    for policy,front,orbit in [('latest',now,b),('matched',late,b),('extrapolated',now,predicted),('median_velocity',now,robust)]:
                        xyz=reconstruct([cameras['front',front],cameras['orbit',late]],points['front',front],orbit)
                        records.append(dict(window=window,clip=clip,side=side,lag=lag,now=now,
                                            latest_orbit=late,omitted=drop,anchor=front,policy=policy,xyz=xyz))
    return records

out=here/'stereo-delivery'
out.mkdir(exist_ok=True)
frozen=out/'rgb-frozen.json'
frozen.write_text(json.dumps(run('rgb'))+'\n')
rows_by_method={'rgb':read(frozen),'projected':run('projected')}
summaries=[]
for source,rows in rows_by_method.items():
    groups=defaultdict(list)
    truth={}
    for r in rows:
        clip=r['clip']
        if clip not in truth:
            with np.load(here.parent/clip/'standing-controller-50hz-d450-world-arms2x/motion.npz') as f:
                truth[clip]=f['positions_y_up'][:,:,[0,2,1]]*[1,-1,1]
        if r['xyz'] is not None:
            wrist=truth[clip][:,20+int(r['side']=='right')]
            for anchor in ('now','anchor'):
                error=100*float(np.linalg.norm(wrist[r[anchor]]-r['xyz']))
                groups[r['lag'],r['policy'],anchor].append(error)
    for (lag,policy,anchor),errors in groups.items():
        summaries.append(dict(source=source,lag=lag,policy=policy,score_at=anchor,reported=len(errors),
                              mean_cm=float(np.mean(errors)),p95_cm=float(np.percentile(errors,95)),max_cm=max(errors)))
assert max(r['max_cm'] for r in summaries if r['source']=='projected' and r['lag']==0)<.001
(out/'scores.json').write_text(json.dumps(summaries,indent=2)+'\n')
for r in summaries:
    if r['lag']==4 and r['score_at']=='now':print(r)
