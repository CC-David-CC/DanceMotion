"""Score input variants against the same projected wrist, side and sampled interval."""
from pathlib import Path
import hashlib
import json
import math
import numpy as np
from PIL import Image, ImageDraw

here=Path(__file__).resolve().parent
source=here.parents[2]/'motiongpt/standing-set/clearance-bank/right-retry/equal-rate'
baseline=json.loads((here/'scores.json').read_text())['results']

def longest(ticks):
    spans=[]
    for i in ticks:
        if not spans or i!=spans[-1][-1]+1:
            spans.append([])
        spans[-1].append(i)
    return max((s for s in spans if len(s)>=3),key=len,default=[])

report={}
for mode in ('original','crop','median','crop-median'):
    path=here/('predictions.json' if mode=='original' else mode+'-predictions.json')
    records=json.loads(path.read_text())
    assert len(records)==102
    results=[]
    for b in baseline:
        take,view,side=b['take'],b['view'],b['side']
        target=np.load(source/take/'capture'/(view+'-targets.npy'))[:,0]
        offset=int(side=='right')
        rows=[r for r in records if r['take']==take and r['view']==view]
        assert [r['tick'] for r in rows]==list(range(len(b['times_s'])))
        measured=[]
        raised=[]
        wrong=[]
        for i,row in enumerate(rows):
            est=row['estimate']
            p=est['points']
            if est['detected_up_to_two']!=1 or not all(side+'_'+part in p for part in ('wrist','shoulder','elbow')):
                continue
            measured.append(i)
            wrist=p[side+'_wrist']
            if wrist[1]>=p[side+'_shoulder'][1]:continue
            raised.append(i)
            xy=np.array(wrist)*est['size']
            if 'crop' in mode:xy += [128,48]  # centered 384-square crop of the 640 x 480 capture
            if math.dist(xy,target[i,20+offset])>=math.dist(xy,target[i,21-offset]):wrong.append(i)
        span=longest(raised)
        actual=[i for i,above in enumerate(b['reference']) if above]
        overlap=len(set(span)&set(actual))
        results.append(dict(take=take,view=view,side=side,measured=measured,raised=raised,wrong_side_raised=wrong,
            longest=span,reference=actual,overlapping_samples=overlap,
            interval_iou=overlap/len(set(span)|set(actual)) if span or actual else None))
    report[mode]=dict(predictions_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),results=results)
(here/'input-comparison.json').write_text(json.dumps(report,indent=2)+'\n')
for mode,result in report.items():
    print(mode,[(r['take'],r['view'],r['side'],len(r['longest']),r['overlapping_samples']) for r in result['results'] if r['longest']])
    print('measured',sum(len(r['measured']) for r in result['results']),'wrong side among above',sum(len(r['wrong_side_raised']) for r in result['results']))

im=Image.new('RGB',(820,655),'white')
draw=ImageDraw.Draw(im)
draw.text((15,12),'Can a closer or cleaner image recover the right wrist?',fill='black',font_size=24)
draw.text((15,52),'Blue = above shoulder     Gray = at or below     Orange = missing     Each column = 0.20 s',fill='black',font_size=16)
for n,base in enumerate(r for r in baseline if r['side']=='right'):
    y=90+n*139
    draw.text((15,y),base['take'].capitalize()+' / '+base['view'],fill='black',font_size=18)
    for k,(mode,label) in enumerate([('original','Full image'),('crop','Center crop'),('median','Median filter'),('crop-median','Crop and filter'),('truth','Projected reference')]):
        top=y+26+k*20
        draw.text((15,top),label,fill='black',font_size=14)
        if mode=='truth':
            values=base['reference']
        else:
            row=next(r for r in report[mode]['results'] if (r['take'],r['view'],r['side'])==
                     (base['take'],base['view'],'right'))
            values=[i in row['raised'] if i in row['measured'] else None for i in range(len(base['times_s']))]
        for i,value in enumerate(values):
            x=175+i*16
            draw.rectangle((x,top,x+14,top+14),fill='#1875a4' if value else '#efad53' if value is None else '#bfc6cb')
im.save(here/'input-comparison.png')
