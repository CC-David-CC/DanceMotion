"""Exercise lateral re-framing and simultaneous distant performers in a deployed room."""
import json
import math
import statistics
import sys
import time
from pathlib import Path

from PIL import Image
import requests

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from live_room import completed_raises

bank=here/'raise-scale'
reference=json.loads((bank/'480/observations.json').read_text())
api='https://arpa.net.ai/dancecoach/private/rooms'
http=requests.Session()
rows=[]
for placement in ('left','right','both'):
    folder=bank/('edge-'+placement)
    folder.mkdir(exist_ok=True)
    opened=http.post(api,headers={'Origin':'https://arpa.net.ai'},timeout=10)
    opened.raise_for_status()
    room=opened.json()
    endpoint=api+'/'+room['id']
    write={'Authorization':'Bearer '+room['cameras'][0],'Content-Type':'image/jpeg'}
    read={'Authorization':'Bearer '+room['viewer']}
    events=[]
    errors=[]
    try:
        time.sleep(3.2)
        clock=http.get(endpoint+'/1/clock',headers=write,timeout=10)
        clock.raise_for_status()
        origin=clock.json()['room_ms']-3050
        for frame in range(1,31):
            canvas=Image.new('RGB',(480,360))
            active=('left','right') if placement=='both' else (placement,)
            for side in active:
                n=1+(frame+5)%30 if placement=='both' and side=='right' else frame
                with Image.open(bank/'160'/f'{n:02}.jpg') as image:
                    panel=image.crop((160,120,320,240))
                canvas.paste(panel,(16 if side=='left' else 304,120))
            jpeg=folder/f'{frame:02}.jpg'
            canvas.save(jpeg,quality=90)
            http.put(endpoint+'/1',data=jpeg.read_bytes(),headers={**write,'X-Draw-Room-Ms':str(origin+100*(frame-1)),
                     'X-Clock-Error-Ms':'2'},timeout=10).raise_for_status()
            seen=http.get(endpoint+'/1',headers=read,params=dict(pose='true',search_second='true'),timeout=10)
            seen.raise_for_status()
            assert int(seen.headers['X-Sequence'])==frame
            pose=json.loads(seen.headers['X-Pose'])
            events.append(dict(id=f'cam1-frame{frame}',frame=frame,**pose))
            if placement!='both':
                x0=16 if placement=='left' else 304
                for joint,pt in pose['points'].items():
                    ref=reference[frame-1]['points'].get(joint)
                    if ref:
                        errors.append(math.hypot(pt[0]*480-(x0+160*ref[0]),pt[1]*360-(120+120*ref[1])))
        found=completed_raises(events,arm_relative=True)
        question='Show the first completed left wrist raise you could measure in these frames.'
        reply=http.post(endpoint+'/1/chat',headers=read,json=dict(frames=list(range(1,25)),question=question),timeout=60)
        reply.raise_for_status()
        answer=reply.json()
    finally:
        http.delete(endpoint,headers=read,timeout=10).raise_for_status()
    (folder/'observations.json').write_text(json.dumps(events,indent=2)+'\n')
    row=dict(placement=placement,detected_counts=[sum(e['detected_up_to_two']==n for e in events) for n in range(3)],
             recovered_by_side_search=sum(bool(e.get('side_crop_regions')) for e in events),
             raises=found,landmarks_compared=len(errors),median_disagreement_px=statistics.median(errors) if errors else None,
             median_inference_ms=statistics.median(e['inference_ms'] for e in events),chat=dict(question=question,
             answer=answer['answer'],replay_peaks=[r['peak_id'] for r in answer['raise_replays']]))
    if placement=='both':
        def panel(points):
            shoulders=[points.get(side+'_shoulder') for side in ('left','right')]
            if all(shoulders):
                for name,start in [('left',16),('right',304)]:
                    if all(start <= p[0]*480 < start+160 and 120 <= p[1]*360 < 240 for p in shoulders):
                        return name
            return None
        row['two_detections_in_distinct_source_panels']=sum(
            {panel(p) for p in e.get('candidates',[])}=={'left','right'} for e in events)
    rows.append(row)
    print(placement,row['detected_counts'],row['chat'],flush=True)
(bank/'edge-results.json').write_text(json.dumps(rows,indent=2)+'\n')
