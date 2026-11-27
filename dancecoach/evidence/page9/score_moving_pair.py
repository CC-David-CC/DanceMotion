"""Measure the deployed detector and shoulder association on two moving, separated subjects."""
from io import BytesIO
import json
from pathlib import Path
import subprocess
from itertools import groupby

from PIL import Image
import requests
from selenium import webdriver
from selenium.webdriver.chrome.service import Service

here=Path(__file__).resolve().parent
root=here.parents[1]
out=here/'moving-pair'
out.mkdir(exist_ok=True)
fps=10
count=30

def panel(name):
    # Center crop to the camera panel's aspect ratio before resizing.
    return subprocess.check_output(['ffmpeg','-v','error','-i',str(root/'site/9'/f'{name}.mp4'),
        '-vf',f'fps={fps},crop=ih*3/4:ih,scale=240:320','-frames:v',str(count),
        '-pix_fmt','rgb24','-f','rawvideo','-'])

panels=[panel(name) for name in ('jacks','plie')]
stride=240*320*3
assert all(len(data)==stride*count for data in panels)
base='https://arpa.net.ai/dancecoach/private/rooms'
session=requests.Session()
session.headers.update({'Origin':'https://arpa.net.ai'})
response=session.post(base,timeout=10)
response.raise_for_status()
room=response.json()
path=base+'/'+room['id']
viewer={'Authorization':'Bearer '+room['viewer']}
sender={'Authorization':'Bearer '+room['cameras'][0],'Content-Type':'image/jpeg'}
rows=[]
try:
    for i in range(count):
        image=Image.new('RGB',(480,320))
        for j,data in enumerate(panels):
            image.paste(Image.frombytes('RGB',(240,320),data[i*stride:(i+1)*stride]),(240*j,0))
        jpeg=BytesIO()
        image.save(jpeg,'JPEG',quality=85)
        payload=jpeg.getvalue()
        (out/f'{i:03}.jpg').write_bytes(payload)
        session.put(path+'/1',data=payload,headers=sender,timeout=10).raise_for_status()
        r=session.get(path+'/1?pose=true',headers=viewer,timeout=10)
        r.raise_for_status()
        assert int(r.headers['X-Sequence'])==i+1 and r.content==payload
        pose=json.loads(r.headers['X-Pose'])
        rows.append(dict(time_s=i/fps,detected=pose['detected_up_to_two'],
                         candidates=pose.get('candidates',[]),single=pose['points']))
finally:
    session.delete(path,headers=viewer,timeout=10).raise_for_status()

opts=webdriver.ChromeOptions()
opts.add_argument('--headless=new')
opts.add_argument('--no-sandbox')
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=opts) as browser:
    browser.get('https://arpa.net.ai/dancecoach/9/live/')
    matches=browser.execute_async_script("""
        const [rows,done]=arguments;
        import('./inspect-pose.js').then(({matchShoulders})=>done(rows.map((r,i)=>
          i?matchShoulders(rows[i-1].candidates,r.candidates,[480,320]):null)));
    """,rows)

def lane(points):
    if not all(name in points for name in ('left_shoulder','right_shoulder')):
        return None
    return int((points['left_shoulder'][0]+points['right_shoulder'][0])/2>=.5)

correct=errors=0
for i,(row,match) in enumerate(zip(rows,matches)):
    row['source_panels']=[lane(p) for p in row['candidates']]
    row['assignment']=match
    row['correct_pair_transition']=False
    if match is not None:
        old=rows[i-1]['source_panels']
        new=[row['source_panels'][j] for j in match]
        row['correct_pair_transition']=sorted(old)==[0,1] and old==new
        correct+=row['correct_pair_transition']
        errors+=not row['correct_pair_transition']
longest=max((sum(1 for _ in run)+1 for valid,run in groupby(rows,key=lambda r:r['correct_pair_transition']) if valid),default=int(any(r['detected']==2 for r in rows)))
summary=dict(frames=count,sample_rate_hz=fps,paired_detections=sum(r['detected']==2 for r in rows),
             possible_transitions=count-1,correct_pair_transitions=correct,incorrect_accepted_transitions=errors,
             longest_correct_run_frames=longest)
sources=[json.loads((root/'fixtures'/folder/'source.json').read_text()) for folder in ('jumping-jacks','plie')]
(out/'results.json').write_text(json.dumps(dict(summary=summary,sources=sources,
    modifications='First three seconds of the saved excerpts, center cropped, resized, and joined side by side at 10 Hz. JPEG quality 85.',
    frame_license='CC BY-SA 4.0',reference='Ground truth for association is source panel, left jacks and right plié. No collision or crossing.',frames=rows),indent=2)+'\n')
print(summary)
