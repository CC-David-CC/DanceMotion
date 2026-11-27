"""Score the deployed snapshot estimator on licensed real footage at several sampling phases."""
from io import BytesIO
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from PIL import Image
import requests

root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root))
from live_room import completed_raises

directory=root/'fixtures/jumping-jacks'
source=json.loads((directory/'source.json').read_text())
video=directory/'Jumping_jacks_and_burpees.webm'
assert hashlib.sha1(video.read_bytes()).hexdigest()==source['original_sha1']
raw=subprocess.check_output(['ffmpeg','-loglevel','error','-i',str(video),'-t','3','-vf','fps=10,scale=480:360',
                             '-pix_fmt','rgb24','-f','rawvideo','-'])
frame_bytes=480*360*3
assert len(raw)==30*frame_bytes
api='https://arpa.net.ai/dancecoach/private/rooms'
http=requests.Session()
r=http.post(api,headers={'Origin':'https://arpa.net.ai'},timeout=10)
r.raise_for_status()
room=r.json()
endpoint=api+'/'+room['id']
read={'Authorization':'Bearer '+room['viewer']}
write={'Authorization':'Bearer '+room['cameras'][0],'Content-Type':'image/jpeg'}
events=[]
try:
    for i in range(30):
        output=BytesIO()
        Image.frombytes('RGB',(480,360),raw[i*frame_bytes:(i+1)*frame_bytes]).save(output,'JPEG',quality=75)
        r=http.put(endpoint+'/1',headers=write,data=output.getvalue(),timeout=10)
        r.raise_for_status()
        r=http.get(endpoint+'/1',params={'pose':'true'},headers=read,timeout=10)
        r.raise_for_status()
        assert int(r.headers['X-Sequence'])==i+1
        pose=json.loads(r.headers['X-Pose'])
        events.append(dict(id=f'cam1-frame{i+1}',frame=i+1,source_time_s=i/10,**pose))
finally:
    http.delete(endpoint,headers=read,timeout=10).raise_for_status()
results=[]
for stride in (1,2,4):
    for phase in range(stride):
        # Simulate a slower sender: sequence numbers count submitted snapshots.
        observed=[dict(e,frame=i+1) for i,e in enumerate(events[phase::stride])]
        found=completed_raises(observed)
        results.append(dict(hz=10/stride,phase_s=phase/10,
                            counts={side:sum(r['side']==side for r in found) for side in ('left','right')},
                            raises=found))
report=dict(source=source, sampling='10 Hz decoded RGB, resized to 480x360 then JPEG quality 75; lower rates are deterministic subsamples',
            observations=events,results=results)
Path(__file__).with_name('recorded-jacks.json').write_text(json.dumps(report,indent=2)+'\n')
for row in results:print(row['hz'],row['phase_s'],row['counts'])
