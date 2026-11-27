"""Trace scene placements, projection order, and identity of every published observation."""
import json,hashlib
from pathlib import Path
import numpy as np
import sys
here=Path(__file__).resolve().parent
root=here.parent
sys.path.insert(0,str(root))
from reference_assignment import reference_assignment
scene=root/'travel-scenes/travel-two'
cap=scene/'blender-shared'
out=root.parents[1]/'site/7/travel'
out.mkdir(exist_ok=True,parents=True)
report=json.loads((cap/'report.json').read_text())
times=np.arange(101)/50
with np.load(scene/'world-motion.npz') as f:
    pos=f['positions_y_up']
for i,tr in enumerate(report['tracks']):
    file=root.parent/'standing-set'/tr['source']
    assert hashlib.sha256(file.read_bytes()).hexdigest()==tr['realized_sha256']
    start=tr['source_start_tick']
    with np.load(file) as m:
        np.testing.assert_allclose(m['positions_y_up'][start:start+101]@np.array(tr['rotation']).T+tr['translation_m'],pos[:,i])
xyz=pos[..., [0,2,1]]*[1,-1,1]
shots=json.loads((here/'inputs.json').read_text())
matches={}
error=0.
views={}
for view in ['front','orbit']:
    with np.load(cap/(view+'.npz')) as f:
        x=f['uv_px'][:,0,0,0]-f['uv_px'][:,1,0,0]
        changes=np.flatnonzero(np.sign(x[1:])!=np.sign(x[:-1]))+1
        views[view]=dict(order_reversals=changes.tolist(),cross_person_frames=int(np.any(f['first_surface_class']==3,axis=(1,2)).sum()))
        for s in (s for s in shots if s['view']==view):
            t=s['tick'];xy=f['uv_px'][t]
            camera=np.array(s['K'])@np.array(s['extrinsic'])[:3]
            uv=xyz[t]@camera[:,:3].T+camera[:,3]
            error=max(error,float(np.linalg.norm(uv[:,:,:2]/uv[:,:,2:]-xy,axis=2).max()))
            matches[t,view],_=reference_assignment(s['poses'],xy,report['joints'])
assert error<.001 and len(views['front']['order_reversals'])>=1
rows=json.loads((here/'fixed.json').read_text())
tracks={};counts={}
for r in rows:
    t=r['tick'];ref=matches[t,'front'].get(r['front'])
    if r['state']=='stereo' and ref!=matches[t,'orbit'].get(r['orbit']):ref=None
    reference=report['tracks'][ref]['id'] if ref is not None else None
    history=tracks.setdefault(r['track'],[])
    anchor=history[0]['reference'] if history else reference
    outcome='unresolved' if None in (reference,anchor) else 'correct' if reference==anchor else 'wrong'
    history.append(dict(tick=t,state=r['state'],reference=reference,outcome=outcome))
    key=r['state']+'_'+outcome;counts[key]=counts.get(key,0)+1
cross=views['front']['order_reversals'][0]
bridges=[]
for k,history in tracks.items():
    pre=[i for i,r in enumerate(history) if r['state']=='stereo' and r['tick']<=cross-10]
    post=[i for i,r in enumerate(history) if r['state']=='stereo' and r['tick']>=cross+10]
    if pre and post:
        segment=history[pre[-1]:post[0]+1]
        bridges.append(dict(track=k,first=segment[0]['tick'],last=segment[-1]['tick'],observations=len(segment),
                            max_gap_s=float(np.diff([r['tick'] for r in segment]).max()/50),
                            verified=all(r['outcome']=='correct' for r in segment)))
summary=dict(bridges=bridges,views=views,opportunities=202,source_travel_m=[t['horizontal_travel_m'] for t in report['tracks']],
             counts=counts,tracks=tracks,max_error_px=error,decisions_sha256=hashlib.sha256((here/'fixed.json').read_bytes()).hexdigest())
(out/'evaluation.json').write_text(json.dumps(summary,indent=2)+'\n')
print(views,counts,len(tracks))
