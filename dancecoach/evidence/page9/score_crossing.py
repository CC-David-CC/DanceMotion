"""Score the live observer and association using the composited interiors at both shoulders."""
import json
from pathlib import Path

from PIL import Image
import requests
from selenium import webdriver
from selenium.webdriver.chrome.service import Service

folder=Path(__file__).resolve().parent/'crossing'
base='https://arpa.net.ai/dancecoach/private/rooms'
s=requests.Session()
s.headers.update(Origin='https://arpa.net.ai')
r=s.post(base,timeout=10)
r.raise_for_status()
room=r.json()
path=base+'/'+room['id']
viewer={'Authorization':'Bearer '+room['viewer']}
sender={'Authorization':'Bearer '+room['cameras'][0],'Content-Type':'image/jpeg'}
rows=[]
def owner(points,mask):
    ids=[]
    for joint in ('left_shoulder','right_shoulder'):
        if joint not in points:return None
        x,y=points[joint]
        ids.append(mask.getpixel((min(mask.width-1,int(x*mask.width)),min(mask.height-1,int(y*mask.height)))))
    return ids[0] if ids[0] and ids[0]==ids[1] else None

try:
    for i,jpeg in enumerate(sorted(folder.glob('*.jpg'))):
        s.put(path+'/1',data=jpeg.read_bytes(),headers=sender,timeout=10).raise_for_status()
        r=s.get(path+'/1?pose=true&search_second=true',headers=viewer,timeout=10)
        r.raise_for_status()
        assert int(r.headers['X-Sequence'])==i+1
        pose=json.loads(r.headers['X-Pose'])
        candidates=pose.get('candidates',[pose['points']] if pose['detected'] else [])
        with Image.open(jpeg.with_suffix('.png')) as mask:
            owners=[owner(p,mask) for p in candidates]
        rows.append(dict(frame=i+1,candidates=candidates,owners=owners,detected=len(candidates),
                         crop_recovered=pose.get('second_from_crop',False)))
finally:
    s.delete(path,headers=viewer,timeout=10).raise_for_status()
assert len(rows)==30
options=webdriver.ChromeOptions()
options.add_argument('--headless=new')
options.add_argument('--no-sandbox')
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options) as b:
    b.get('https://arpa.net.ai/dancecoach/9/live/')
    matches=b.execute_async_script("""
        const [rows,done]=arguments;
        import('./inspect-pose.js').then(({matchShoulders:m})=>done(rows.map((r,i)=>
          i?m(rows[i-1].candidates,r.candidates,[480,320]):null)));
    """,rows)
for i,(row,m) in enumerate(zip(rows,matches)):
    row['assignment']=m
    if m is None:
        row['verdict']='no link'
    else:
        old=rows[i-1]['owners']
        new=[row['owners'][j] for j in m]
        if None in old+new:row['verdict']='unresolved ownership'
        elif set(old)!={1,2} or set(new)!={1,2}:row['verdict']='duplicate source'
        elif old!=new:row['verdict']='switched source'
        else:row['verdict']='both correct'
summary={key:sum(r['verdict']==key for r in rows[1:]) for key in
         ('no link','both correct','unresolved ownership','duplicate source','switched source')}
summary['two_pose_frames']=sum(r['detected']==2 for r in rows)
(folder/'results.json').write_text(json.dumps(dict(summary=summary,frames=rows,
    fixture='Jacks moves right behind plié moving left. Both performers come from separately masked recordings. 30 frames at source 10 Hz.',
    evaluation='Each detected shoulder must project inside the same source layer with alpha > 0.95 and without an overlying ambiguous edge. This verifies pixel ownership at the predicted shoulders, not anatomical localization accuracy.',
    sources=json.loads((folder.parent/'moving-pair/results.json').read_text())['sources'],
    composite_license='CC BY-SA 4.0'),indent=2)+'\n')
print(summary)
