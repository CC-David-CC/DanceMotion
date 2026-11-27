"""Send the published oblique snapshots to the deployed RGB observer."""
import base64
import hashlib
import io
import json
from pathlib import Path
from urllib.request import Request, urlopen

from PIL import Image

here = Path(__file__).resolve().parent
fixture = here.parents[2]/'site/10/camera-gap/retry.json'
data = json.loads(fixture.read_bytes())
base = 'https://arpa.net.ai/dancecoach/private/rooms'
with urlopen(Request(base, data=b'', headers={'Origin':'https://arpa.net.ai'}), timeout=15) as response:
    room = json.load(response)
url = base+'/'+room['id']
def request(suffix, token, method='GET', body=None):
    return urlopen(Request(url+suffix, method=method, data=body,
                           headers={'Authorization':'Bearer '+token,'Content-Type':'image/jpeg'}),timeout=15)

records = []
try:
    for frame in data['gap']['frames']:
        original = base64.b64decode(data['images'][frame['image']].split(',')[1])
        image = Image.open(io.BytesIO(original)).convert('RGB')
        w,h = image.size
        for variant in ['original','center_80_percent']:
            body=original
            x=y=0
            if variant!='original':
                x,y=round(w*.1),round(h*.1)
                encoded=io.BytesIO()
                image.crop((x,y,w-x,h-y)).save(encoded,format='JPEG',quality=95)
                body=encoded.getvalue()
            with request('/2',room['cameras'][1],'PUT',body) as response:
                assert response.status==204
            with request('/2?pose=true',room['viewer']) as response:
                assert response.read()==body
                pose=json.loads(response.headers['X-Pose'])
            records.append(dict(frame=frame['frame'],variant=variant,source_size=[w,h],
                                crop_origin=[x,y],input_sha256=hashlib.sha256(body).hexdigest(),pose=pose))
finally:
    with request('',room['viewer'],'DELETE'):
        pass
(here/'predictions.json').write_text(json.dumps(dict(fixture_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest(),
                                                   records=records),indent=2)+'\n')
