"""Build the discussion record from the two studio-color RGB crops and frozen poses."""
import hashlib
import json
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
native=json.loads((here/'predictions.json').read_text())
boxes= (here/'boxes.json').read_bytes()
assert hashlib.sha256(boxes).hexdigest()==native['manifest_sha256']
assert all(len(row['boxes'])==2 for row in json.loads(boxes))
events=[]
frame_heights={}
for camera,view in [('front','front'),('diagonal','orbit')]:
    rows=sorted((r for r in native['rows'] if r['view']==view),key=lambda r:r['tick'])
    assert [r['tick'] for r in rows]==list(range(27))
    for index,subject in enumerate(('red','green')):
        samples=[]
        for row in rows:
            assert len(row['poses'])==2
            pose=row['poses'][index]
            ids=[6,8,10]
            xy=np.array(pose['points'])[ids]
            lengths=np.linalg.norm(np.diff(xy,axis=0),axis=1)
            if min(pose['scores'][i] for i in ids)<.2 or min(lengths)<2 or not ((xy>=0)&(xy<[640,480])).all():
                continue
            h=float((xy[0,1]-xy[2,1])/sum(lengths))
            samples.append((row['tick'],h))
        frame_heights[f'{camera}-{subject}']={str(t):round(h,3) for t,h in samples}
        hits=[s for s in samples if s[1]>.1]
        tick,height=hits[0] if hits else max(samples,key=lambda s:s[1])
        events.append(dict(id=f'{camera}-{subject}',camera=camera,subject=subject,
                           observation='first qualifying sample' if hits else 'no qualifying sample; cited highest available estimate',
                           time_s=tick/10,height_arm_lengths=round(height,3),qualifying_samples=len(hits),
                           available_samples=len(samples),total_samples=len(rows)))
out=here.parents[3]/'site/7/crossing/duet-observations.json'
out.write_text(json.dumps(dict(events=events,frame_heights=frame_heights,model_sha256=native['model_hashes']['model.safetensors'],
    sample_period_s=.1,criterion='right wrist more than 0.1 projected arm lengths above right shoulder',session='clearance-duet-2107'),indent=2))
print([(e['id'],e['time_s'],e['qualifying_samples']) for e in events])
