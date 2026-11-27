"""Compare the two preselected person-box cutoffs on seed 471's front and oblique raise."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('stage', choices=('prepare','score'))
args = parser.parse_args()
def read(path):
    return json.loads(path.read_text())

native = read(here/'native.json')
boxes = read(here/'boxes.json')
low = here/'low'
low.mkdir(exist_ok=True)
for item,row in zip(boxes,native['rows'],strict=True):
    assert all(item[k]==row[k] for k in ('case','view','tick'))
    assert item['sha256']==hashlib.sha256((here/'rgb'/item['path']).read_bytes()).hexdigest()
    def proposals(cut):
        return [[x,y,r-x,b-y] for p in row['people'] if p['score']>=cut for x,y,r,b in [p['box']]]
    assert item['boxes']==proposals(.8)
    item['boxes']=proposals(.7)
if args.stage=='prepare':
    (low/'boxes.json').write_text(json.dumps(boxes)+'\n')
    raise SystemExit

assert boxes==read(low/'boxes.json')
batch=read(low/'predictions.json')
assert batch['manifest_sha256']==hashlib.sha256((low/'boxes.json').read_bytes()).hexdigest()
config=read(here.parent/'raise-crop-results.json')['trials']['seed471']
video=here.parent/'raise-right-471-two-views.mp4'
assert hashlib.sha256(video.read_bytes()).hexdigest()==config['video_sha256']
rig=here.parents[2]/'motiongpt/standing-set/candidates/raise-right-261125471/standing-controller-50hz-d450-world-arms2x/blender-views/calibration-and-joints.json'
views=read(rig)['views']
rows=[]
for obs,row in zip(batch['rows'],native['rows'],strict=True):
    assert all(obs[k]==row[k] for k in ('case','view','tick'))
    frame=row['tick']
    truth=np.asarray(views[row['view']]['pixels'])[frame*10,[17,19,21],:2]
    dy=truth[0,1]-truth[2,1]
    reference=float(dy/np.linalg.norm(np.diff(truth,axis=0),axis=1).sum())
    proposals=list(zip([p for p in row['people'] if p['score']>=.7],obs['poses'],strict=True))
    for cut in (.7,.8):
        poses=[pose for person,pose in proposals if person['score']>=cut]
        rec=dict(view=row['view'],frame=frame,cutoff=cut,boxes=len(poses),reference=reference,estimate=None)
        if len(poses)==1:
            arm=np.asarray(poses[0]['points'])[[6,8,10]]
            lengths=np.linalg.norm(np.diff(arm,axis=0),axis=1)
            if lengths.min()>=2 and min(poses[0]['scores'][i] for i in (6,8,10))>=.2:
                left_wrist=np.array(views[row['view']]['pixels'][frame*10][20][:2])
                rec.update(opposite_wrist_distance_px=float(np.linalg.norm(arm[2]-left_wrist)),estimate=float((arm[0,1]-arm[2,1])/lengths.sum()),wrist_error_px=float(np.linalg.norm(arm[2]-truth[2])))
        rows.append(rec)
summary=[]
for view in views:
    for cut in (.8,.7):
        group=[r for r in rows if r['cutoff']==cut and r['view']==view]
        usable=[r for r in group if r['estimate'] is not None]
        summary.append(dict(view=view,cutoff=cut,total=len(group),usable=len(usable),
            source_above=sum(r['reference']>0 for r in group),
            correct_above=sum(r['reference']>0 and r['estimate']>0 for r in usable),
            false_above=sum(r['reference']<=0 and r['estimate']>0 for r in usable),
            within_10px=sum(r['wrist_error_px']<=10 for r in usable)))
(here/'evaluation.json').write_text(json.dumps(dict(video_sha256=config['video_sha256'],summary=summary,rows=rows),indent=2)+'\n')
print(summary)
