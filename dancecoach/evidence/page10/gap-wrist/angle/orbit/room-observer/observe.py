"""Run the deployed observer on RGB alone and freeze per-view responses before scoring."""
import hashlib
import io
import json
from pathlib import Path
import argparse
import requests
from PIL import Image

here=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('take')
parser.add_argument('--capture-root',type=Path,default=here.parent)
parser.add_argument('--output-root',type=Path,default=here)
parser.add_argument('--conditions',nargs='+',default=['green','room'])
args=parser.parse_args()
take=args.take
capture=args.capture_root/take
output=args.output_root/take
base='https://arpa.net.ai/dancecoach/private/rooms'
with requests.Session() as http:
    http.headers['Origin']='https://arpa.net.ai'
    result=http.post(base,timeout=15)
    result.raise_for_status()
    room=result.json()
    url=base+'/'+room['id']
    def auth(token):return {'Authorization':'Bearer '+token}
    try:
        for condition in args.conditions:
            records=[]
            for slot,view in enumerate(('front','oblique'),1):
                files=sorted((capture/condition/'rgb'/view).glob('*.png'))
                assert len(files)==len(json.loads((capture/'cameras.json').read_text())['time_s'])
                for i in range(0,len(files),10):
                    path=files[i]
                    buf=io.BytesIO()
                    with Image.open(path) as img:img.save(buf,format='JPEG',quality=88)
                    body=buf.getvalue()
                    archive=output/condition/view
                    archive.mkdir(parents=True,exist_ok=True)
                    (archive/path.with_suffix('.jpg').name).write_bytes(body)
                    response=http.put(f'{url}/{slot}',data=body,headers={**auth(room['cameras'][slot-1]),'Content-Type':'image/jpeg'},timeout=15)
                    response.raise_for_status()
                    for _ in range(3):
                        response=http.get(f'{url}/{slot}?pose=true',headers=auth(room['viewer']),timeout=15)
                        response.raise_for_status()
                        if 'X-Pose' in response.headers:break
                    assert response.content==body
                    estimate=json.loads(response.headers['X-Pose'])
                    records.append(dict(view=view,tick=i,jpeg_sha256=hashlib.sha256(body).hexdigest(),estimate=estimate))
            (output/f'{condition}.json').write_text(json.dumps(records,separators=(',',':'))+'\n')
    finally:
        http.delete(url,headers=auth(room['viewer']),timeout=15).raise_for_status()
