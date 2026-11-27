"""Verify the projected crossing and score frozen track continuity at both capture rates."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

here=Path(__file__).resolve().parent
root=here.parent
sys.path.insert(0,str(root))
from reference_assignment import reference_assignment
scene=root/'crossing-scenes/orbit-two'
folder=scene/'blender-shared'
out=root.parents[1]/'site/7/crossing'
out.mkdir(exist_ok=True,parents=True)
report=json.loads((folder/'report.json').read_text())
names=report['joints']
ids=[t['id'] for t in report['tracks']]
with np.load(scene/'world-motion.npz') as f:
    world=f['positions_y_up'][...,[0,2,1]]*[1,-1,1]
    times=f['time_s']
assert world.shape==(101,2,22,3) and np.allclose(np.diff(times),.02)
peak=0.
for s in report['shots']:
    assert hashlib.sha256((folder/s['path']).read_bytes()).hexdigest()==s['sha256']
    v,t=s['view'],s['tick']
    camera=np.array(s['K'])@np.array(s['world_to_camera_cv'])[:3]
    clip=world[t]@camera[:,:3].T+camera[:,3]
    with np.load(folder/(v+'.npz')) as f:
        assert f['ticks'][t]==t
        peak=max(peak,float(np.linalg.norm(clip[:,:,:2]/clip[:,:,2:]-f['uv_px'][t],axis=2).max()))
assert peak<.001 and len(report['shots'])==202
with np.load(folder/'orbit.npz') as f:
    delta=f['uv_px'][:,0,0,0]-f['uv_px'][:,1,0,0]
    change,=np.flatnonzero(np.sign(delta[1:])!=np.sign(delta[:-1]))+1
    blocked=(f['first_surface_class']==next(int(k) for k,v in report['classes'].items() if v=='other_dancer')).sum(axis=(1,2))
with np.load(folder/'front.npz') as f:
    order=f['uv_px'][:,0,0,0]-f['uv_px'][:,1,0,0]
    assert np.all(order*order[0]>0)
summary=dict(cross_tick=int(change),source_time_s=float(times[change]),max_projection_error_px=peak,
             orbit_frames_with_cross_person_rays=int((blocked>0).sum()),source_fps=50,reference_ids=ids,modes={})
def metrics(rows,ticks):
    selected=[r for r in rows if r['tick'] in ticks and r['observations']>=2]
    correct=sum(r['outcome']=='same' for r in selected)
    return dict(opportunities=2*len(ticks),reported=len(selected),correct=correct,
                wrong=sum(r['outcome']=='different' for r in selected),unresolved=sum(r['outcome']=='unresolved' for r in selected))
for mode in ('dense','sparse','dense-gap','perfect'):
    shots=json.loads((here/(mode+'-inputs.json')).read_text())
    decisions=json.loads((here/(mode+'-decisions.json')).read_text())
    matches={}
    for s in shots:
        t,v=s['tick'],s['view']
        with np.load(folder/(v+'.npz')) as f:
            matches[t,v],_=reference_assignment(s['poses'],f['uv_px'][t],names)
    if mode=='dense':
        coverage={}
        for phase,ticks in [('all',range(101)),('obstructed',np.flatnonzero(blocked)),('no_cross_person_ray',np.flatnonzero(blocked==0))]:
            counts=dict(opportunities=len(ticks)*2,front=0,orbit=0,both=0,correct_stereo=0,correct_confirmed=0)
            for t in ticks:
                sets=[set(matches[t,v].values()) for v in ['front','orbit']]
                counts['front']+=len(sets[0]);counts['orbit']+=len(sets[1]);counts['both']+=len(sets[0]&sets[1])
                for r in decisions:
                    if r['tick']==t:
                        a,b=[matches[t,v].get(i) for v,i in zip(r['views'],r['detections'])]
                        if a is not None and a==b:
                            counts['correct_stereo']+=1
                            counts['correct_confirmed']+=int(r['observations']>=2)
            coverage[phase]=counts
        summary['torso_coverage']=coverage
    groups={}
    for row in decisions:
        refs=[matches[row['tick'],v].get(i) for i,v in zip(row['detections'],row['views'])]
        row['outcome']='unresolved' if None in refs else 'same' if refs[0]==refs[1] else 'different'
        row['reference_ids']=[None if i is None else ids[i] for i in refs]
        if row['track'] is not None:groups.setdefault(row['track'],[]).append(row)
    bridges=[]
    switches=verified=0
    for track,rows in groups.items():
        for a,b in zip(rows,rows[1:]):
            if a['outcome']==b['outcome']=='same':
                verified+=1
                switches+=a['reference_ids'][0]!=b['reference_ids'][0]
        # Require a confirmed observation at least 0.2 seconds either side.
        before=[i for i,r in enumerate(rows) if r['tick']<=change-10 and r['observations']>=2]
        after=[i for i,r in enumerate(rows) if r['tick']>=change+10 and r['observations']>=2]
        if before and after:
            segment=rows[before[-1]:after[0]+1]
            good=all(r['outcome']=='same' and r['reference_ids'][0]==segment[0]['reference_ids'][0] for r in segment)
            bridges.append(dict(track=track,verified=good,reference=segment[0]['reference_ids'][0] if good else None,
                                first=segment[0]['tick'],last=segment[-1]['tick'],observations=len(segment),
                                max_gap_s=float(np.diff([times[r['tick']] for r in segment]).max())))
    summary['modes'][mode]=dict(all=metrics(decisions,{s['tick'] for s in shots}),shared_ticks=metrics(decisions,set(range(0,101,10))),
                                verified_links=verified,switches=switches,bridges=bridges)
    (out/(mode+'-evaluation.json')).write_text(json.dumps(decisions,separators=(',',':'))+'\n')
(out/'scores.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary))
