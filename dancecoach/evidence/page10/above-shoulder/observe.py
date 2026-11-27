"""Send only rendered JPEGs to the deployed live observer, then freeze its replies."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import requests
from PIL import Image, ImageFilter

here=Path(__file__).resolve().parent
source=here.parents[2]/'motiongpt/standing-set/clearance-bank/right-retry/equal-rate'
base='https://arpa.net.ai/dancecoach/private/rooms'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--input',choices=('original','crop','median','crop-median'),default='original')
mode=parser.parse_args().input
records=[]
with requests.Session() as http:
    http.headers['Origin']='https://arpa.net.ai'
    created=http.post(base,timeout=15)
    created.raise_for_status()
    room=created.json()
    url=base+'/'+room['id']
    viewer={'Authorization':'Bearer '+room['viewer']}
    try:
        for take in ('original','retry'):
            for slot,view in enumerate(('front','orbit'),1):
                feeds=sorted((source/take/'capture'/view).glob('*.png'))
                assert feeds
                for i,path in enumerate(feeds):
                    assert int(path.stem)==i
                    with Image.open(path) as image:
                        buffer=io.BytesIO()
                        image=image.convert('RGB')
                        if 'crop' in mode:
                            w,h=image.size
                            width=round(.8*h)
                            x,y=(w-width)//2,(h-width)//2
                            image=image.crop((x,y,x+width,y+width))
                        if 'median' in mode:
                            image=image.filter(ImageFilter.MedianFilter(3))
                        image.save(buffer,format='JPEG',quality=88)
                    jpeg=buffer.getvalue()
                    headers={'Authorization':'Bearer '+room['cameras'][slot-1],'Content-Type':'image/jpeg'}
                    http.put(f'{url}/{slot}',data=jpeg,headers=headers,timeout=15).raise_for_status()
                    for _ in range(3):
                        response=http.get(f'{url}/{slot}?pose=true',headers=viewer,timeout=15)
                        response.raise_for_status()
                        assert response.content==jpeg
                        if 'X-Pose' in response.headers:break
                    records.append(dict(take=take,view=view,tick=i,jpeg_sha256=hashlib.sha256(jpeg).hexdigest(),
                                        estimate=json.loads(response.headers['X-Pose'])))
    finally:
        http.delete(url,headers=viewer,timeout=15).raise_for_status()
output=here/('predictions.json' if mode=='original' else mode+'-predictions.json')
output.write_text(json.dumps(records,separators=(',',':'))+'\n')
