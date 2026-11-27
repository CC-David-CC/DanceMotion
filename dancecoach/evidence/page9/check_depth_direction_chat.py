"""Probe the deployed stereo conversation with a single synthetic measurement at one target time."""
import json
from pathlib import Path

import requests

rooms = 'https://arpa.net.ai/dancecoach/private/rooms'
response = requests.post(rooms,headers={'Origin':'https://arpa.net.ai'},timeout=10)
response.raise_for_status()
room = response.json()
url = rooms+'/'+room['id']
headers = {'Authorization':'Bearer '+room['viewer']}
output = []
try:
    for bracket,question in [
        (False,'Was my right wrist moving toward camera 1 or away from it?'),
        (True,'There are three frames here. Did my right hand get closer to camera 1 between the first and last frame?'),
        (False,'How far was my right wrist from camera 1 along its optical axis in this sample?')]:
        frames = [dict(frame=1,draw_ms=t,error_ms=1) for t in (20,5 if bracket else 20)]
        if bracket:
            frames.append(dict(frame=2,draw_ms=35,error_ms=1))
        body = dict(question=question,frames=frames,inspected_landmark='right_wrist',
                    left=dict(depth_cm=230,reach_percent=80),right=dict(depth_cm=210,reach_percent=85))
        r = requests.post(url+'/stereo-chat',headers=headers,json=body,timeout=90)
        r.raise_for_status()
        reply = r.json()
        output.append(dict(question=question,frames=frames,answer=reply['answer'],
                           citations=[e['id'] for e in reply['events']]))
finally:
    requests.delete(url,headers=headers,timeout=10).raise_for_status()
assert all(r['citations']==['stereo-estimate'] for r in output)
for row in output[:2]:
    assert 'second depth measurement' in row['answer'],row
assert 'bracket' in output[1]['answer'] and '210 cm' in output[2]['answer']
print(json.dumps(output,indent=2))
(Path(__file__).parent/'stereo-wrist/depth-direction-chat.json').write_text(json.dumps(output,indent=2)+'\n')
