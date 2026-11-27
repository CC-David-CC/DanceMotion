"""Compare full-image and RGB-derived boxes for the staged pose model on preview waves."""
import hashlib
import json
import shutil
import subprocess

import numpy as np
from PIL import Image
from score_preview_wave import folder,root,score_views

stage=folder/'vitpose'
(stage/'rgb').mkdir(parents=True,exist_ok=True)
cases={}
manifest=[]
for build in json.loads((folder/'inventory.json').read_text()):
    cap=root/build['folder']
    case=cap.parent.name
    cases[case]=cap
    observed=cap.parent/'phone-observer'
    for row in json.loads((observed/'observations.json').read_text()):
        v,t=row['view'],row['tick']
        path=observed/f'{v}-{t:02}.jpg'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==row['jpeg_sha256']
        name=f'{case}-{path.name}'
        shutil.copyfile(path,stage/'rgb'/name)
        with Image.open(path) as im:
            red,green,blue=np.array(im,dtype=int).transpose(2,0,1)
        y,x=np.where((red-green>22)&(red-blue>15))
        boxes=[]
        if len(x)>100:
            x0,x1=np.percentile(x,[.5,99.5])
            y0,y1=np.percentile(y,[.5,99.5])
            w,h=x1-x0,y1-y0
            boxes=[[x0-.12*w,y0-.12*h,1.24*w,1.24*h]]
        for method,proposal in [('full',[[0,0,480,360]]),('center',[[120,20,240,320]]),('color',boxes)]:
            manifest.append(dict(case=f'{case}/{method}',view=v,tick=t,boxes=proposal,path=name,sha256=row['jpeg_sha256']))
assert len(manifest)==144
(stage/'boxes.json').write_text(json.dumps(manifest))
shutil.copyfile(root/'motiongpt/ensemble-pilot/carry-evidence/proportions/stereo/vitpose/infer.py',stage/'infer.py')
remote='dancecoach-vision/preview-wave-60ms'
for args in (['rsync','-rt',str(stage/'infer.py'),str(stage/'boxes.json'),str(stage/'rgb'),'llm-60:'+remote+'/'],
             ['ssh','llm-60',f'cd {remote} && PYTHONPATH=$HOME/dancecoach-vision/deps ~/DanceMotion-Kimodo-Pilot/.venv/bin/python infer.py ../point-tracking/detector/torso/box/vitpose/model'],
             ['scp',f'llm-60:{remote}/predictions.json',str(stage/'predictions.json')]):
    subprocess.run(args,check=True)
frozen=json.loads((stage/'predictions.json').read_text())
assert frozen['manifest_sha256']==hashlib.sha256((stage/'boxes.json').read_bytes()).hexdigest()
points={}
for row,item in zip(frozen['rows'],manifest,strict=True):
    assert all(row[k]==item[k] for k in ('case','view','tick'))
    p=row['poses']
    wrist=p[0]['points'][10] if len(p)==1 and p[0]['scores'][10]>=.2 else None
    points.setdefault(row['case'],{})[row['view'],row['tick']]=wrist
scores={key:score_views(cases[key.split('/')[0]],marks) for key,marks in points.items()}
(stage/'scores.json').write_text(json.dumps(scores,indent=2)+'\n')
for key,samples in scores.items():
    accepted=[r['error_cm'] for r in samples if r['accepted']]
    print(key,len(accepted),'accepted;',sum(e<=5 for e in accepted),'within 5 cm')
