"""Inspect wrist/shoulder-only observations against source pixels on a synthetic replay."""
import argparse
import base64
from collections import Counter
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('archive',type=Path)
parser.add_argument('run_report',type=Path)
args=parser.parse_args()
root=Path(__file__).resolve().parents[2]
def read(path):
    return json.loads(path.read_text())
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

archive=args.archive
audit=read(archive/'sampled-rise.json')
poses=read(archive/'rise-pose-responses.json')
review_path=archive/'dancecoach-answer-review.json'
assert digest(review_path)==audit['review_sha256']
media=read(review_path)['replay_media']
calibration=root/read(args.run_report)['calibration_file']
assert digest(calibration)==audit['calibration_sha256']
views=read(calibration)['views']
rows=[]
for name,trial in audit['intervals']['retry'].items():
    camera=1 if name=='front' else 2
    pixels=np.asarray(views[name]['pixels'])[::10,:,:2]
    assert views[name]['resolution']==[320,320]
    for r in trial['rows']:
        key=f"{camera}/{r['frame']}"
        pose=poses[key]
        source=pixels[r['source_candidates']]
        source_dy=source[:,17,1]-source[:,21,1]
        points=pose['points']
        d=dict(view=name,frame=r['frame'],arm_measurable=r['estimate'] is not None,
               source_height_px=[float(source_dy.min()),float(source_dy.max())])
        if pose['detected_up_to_two']==1 and all(k in points for k in ('right_wrist','right_shoulder')):
            wrist=np.asarray(points['right_wrist'])*pose['size']
            shoulder=np.asarray(points['right_shoulder'])*pose['size']
            dy=float(shoulder[1]-wrist[1])
            d['estimated_height_px']=dy
            d['sign_agreement']=('correct' if np.all(np.sign(source_dy)==np.sign(dy)) else
                                 'wrong' if np.all(np.sign(source_dy)!=np.sign(dy)) else 'source ambiguous')
            for label,j in [('right',21),('left',20)]:
                distances=np.linalg.norm(source[:,j]-wrist,axis=1)
                d[label+'_wrist_error_px']=[float(distances.min()),float(distances.max())]
        rows.append(d)
summary={}
for name in views:
    local=[r for r in rows if r['view']==name]
    summary[name]=dict(single_pose_wrist_and_shoulder=dict(Counter(r.get('sign_agreement','missing') for r in local)),
                       extra_without_arm_length=[r for r in local if not r['arm_measurable'] and 'estimated_height_px' in r])
result=dict(source_review_sha256=audit['review_sha256'],summary=summary,rows=rows)
(archive/'shoulder-level.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(summary))
# Mark observed and reference locations at the missing-elbow sample with highest definite source rise.
extra=[r for r in summary['front']['extra_without_arm_length'] if r['source_height_px'][0]>0]
if extra:
    row=max(extra,key=lambda r:r['source_height_px'][0])
    key='1/'+str(row['frame'])
    img=Image.open(io.BytesIO(base64.b64decode(media['images'][key].split(',')[1]))).convert('RGB')
    draw=ImageDraw.Draw(img)
    source_row=next(r for r in audit['intervals']['retry']['front']['rows'] if r['frame']==row['frame'])
    source=np.asarray(views['front']['pixels'])[::10][source_row['source_candidates']]
    for j,color in [(21,'cyan'),(20,'magenta')]:
        for x,y in source[:,j,:2]:
            draw.ellipse((x-5,y-5,x+5,y+5),outline=color,width=2)
    x,y=np.asarray(poses[key]['points']['right_wrist'])*img.size
    draw.line((x-6,y,x+6,y),fill='yellow',width=2)
    draw.line((x,y-6,x,y+6),fill='yellow',width=2)
    draw.text((5,5),f"Camera 1, frame {row['frame']}",fill='white',stroke_width=1,stroke_fill='black')
    draw.text((5,283),'Reference: cyan right, magenta left\nYellow cross: estimated right wrist',fill='white',stroke_width=1,stroke_fill='black')
    img.save(archive/'shoulder-level-example.png')
