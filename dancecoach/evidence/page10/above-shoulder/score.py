"""Compare frozen RGB observations with projected simulation joints at the same camera samples."""
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

here=Path(__file__).resolve().parent
source=here.parents[2]/'motiongpt/standing-set/clearance-bank/right-retry/equal-rate'
pred=here/'predictions.json'
records=json.loads(pred.read_text())
vitpose=json.loads((source/'vitpose-predictions.json').read_text())['rows']
results=[]
def longest(values,times):
    best=None
    start=0
    for end,value in enumerate(values):
        if value!=True:
            start=end+1
        elif end-start>=2:
            duration=round(times[end]-times[start],3)
            if best is None or duration>best['duration_s']:
                best=dict(first_tick=start,last_tick=end,start_s=times[start],end_s=times[end],duration_s=duration)
    return best

for take in ('original','retry'):
    capture=source/take/'capture'
    shots=json.loads((capture/'scene.json').read_text())['shots']
    for view in ('front','orbit'):
        rows=[r for r in records if r['take']==take and r['view']==view]
        times=[round(s['time_s'],3) for s in shots if s['view']==view]
        targets=np.load(capture/(view+'-targets.npy'))[:,0]
        assert [r['tick'] for r in rows]==list(range(len(times))) and len(targets)==len(times)
        np.testing.assert_allclose(np.diff(times),.2)
        for offset,side in enumerate(('left','right')):
            truth=(targets[:,16+offset,1]>targets[:,20+offset,1]).tolist()
            observed=[]
            for r in rows:
                est=r['estimate']
                p=est['points']
                shoulder, wrist, elbow=[p.get(side+'_'+j) for j in ('shoulder','wrist','elbow')]
                measurable=est['detected_up_to_two']==1 and shoulder and wrist and elbow and (shoulder!=elbow or elbow!=wrist)
                observed.append(shoulder[1]>wrist[1] if measurable else None)
            alternative=[]
            for row in rows:
                poses=vitpose[f"{take}-{view}-{row['tick']}.png"]
                p=poses[0] if len(poses)==1 else {}
                shoulder,wrist,elbow=[p.get(side+'_'+j) for j in ('shoulder','wrist','elbow')]
                alternative.append(shoulder[1]>wrist[1] if shoulder and wrist and elbow else None)
            results.append(dict(take=take,view=view,side=side,times_s=times,observed=observed,reference=truth,
                vitpose=alternative,vitpose_run=longest(alternative,times),observed_run=longest(observed,times),reference_run=longest(truth,times)))
report=dict(camera_hz=5,predictions_sha256=hashlib.sha256(pred.read_bytes()).hexdigest(),results=results)
(here/'scores.json').write_text(json.dumps(report,indent=2)+'\n')
im=Image.new('RGB',(780,720),'white')
d=ImageDraw.Draw(im)
d.text((12,12),'Wrist above its shoulder in the camera image',fill='black',font_size=23)
d.text((12,52),'Each column = one camera sample (0.20 s). Blue = above, gray = level or below, orange = unavailable.',fill='black',font_size=14)
for i,row in enumerate(results):
    y=90+i*76
    d.text((12,y+8),f"{row['take']} / {row['view']} / {row['side']}",fill='black',font_size=14)
    for k,key in enumerate(('observed','vitpose','reference')):
        d.text((180,y+18*k),('Live model','ViTPose','Simulation')[k],fill='black',font_size=14)
        for j,value in enumerate(row[key]):
            x=275+j*13
            d.rectangle((x,y+18*k,x+11,y+18*k+13),fill='#227ab1' if value else '#f4a84f' if value is None else '#c8ced3')
im.save(here/'timelines.png')
for r in results:print(r['take'],r['view'],r['side'],r['vitpose_run'],r['reference_run'])
