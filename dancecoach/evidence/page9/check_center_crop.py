"""Exercise the optional live crop search on the retained scale benchmark."""
import io
import json
import math
import statistics
import sys
from pathlib import Path

from PIL import Image
import requests

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1]))
from live_room import completed_raises

bank = here/'raise-scale'
full = json.loads((bank/'480/observations.json').read_text())
api = 'https://arpa.net.ai/dancecoach/private/rooms'
http = requests.Session()
rows = []
for width in (480,320,160):
    response = http.post(api,headers={'Origin':'https://arpa.net.ai'},timeout=10)
    response.raise_for_status()
    room = response.json()
    endpoint = api+'/'+room['id']
    viewer = {'Authorization':'Bearer '+room['viewer']}
    camera = {'Authorization':'Bearer '+room['cameras'][0],'Content-Type':'image/jpeg'}
    def observe(data):
        http.put(endpoint+'/1',headers=camera,data=data,timeout=10).raise_for_status()
        seen = http.get(endpoint+'/1',headers=viewer,params={'pose':'true','search_second':'true'},timeout=10)
        seen.raise_for_status()
        return dict(frame=int(seen.headers['X-Sequence']),**json.loads(seen.headers['X-Pose']))
    events,errors = [],[]
    try:
        for image in sorted((bank/str(width)).glob('*.jpg')):
            event = dict(id=image.name,**observe(image.read_bytes()))
            assert event['frame']==int(image.stem) and event['size']==[480,360]
            events.append(event)
            if event['center_from_crop']:
                reference = full[event['frame']-1]['points']
                for joint,p in event['points'].items():
                    if joint in reference:
                        # The retained render scales about the image center.
                        expected=[.5+(coord-.5)*width/480 for coord in reference[joint]]
                        errors.append(math.hypot((p[0]-expected[0])*480,(p[1]-expected[1])*360))
        blank = io.BytesIO()
        Image.new('RGB',(480,360)).save(blank,'JPEG')
        assert observe(blank.getvalue())['detected_up_to_two']==0
        rises = completed_raises(events,arm_relative=True)
        reply=None
        if width==160:
            question='How many completed left wrist raises were observed in this window? Show me the first.'
            result=http.post(endpoint+'/1/chat',headers=viewer,json=dict(frames=list(range(1,25)),question=question),timeout=45)
            result.raise_for_status()
            answer=result.json()
            reply=dict(question=question,answer=answer['answer'],replays=answer['raise_replays'])
    finally:
        http.delete(endpoint,headers=viewer,timeout=10).raise_for_status()
    (bank/str(width)/'cropped-observations.json').write_text(json.dumps(events,indent=2)+'\n')
    rows.append(dict(width=width,single=sum(e['detected_up_to_two']==1 for e in events),
                     center_recovered=sum(e['center_from_crop'] for e in events),
                     peaks={s:[r['peak'] for r in rises if r['side']==s] for s in ('left','right')},
                     compared_landmarks=len(errors),median_full_image_disagreement_px=statistics.median(errors) if errors else None,
                     median_inference_ms=statistics.median(e['inference_ms'] for e in events),chat=reply))
(bank/'center-crop.json').write_text(json.dumps(rows,indent=2)+'\n')
for row in rows:
    print({k:v for k,v in row.items() if k!='chat'})
    if row['chat']: print(row['chat']['answer'])
