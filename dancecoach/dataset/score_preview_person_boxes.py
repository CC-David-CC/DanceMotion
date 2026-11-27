"""Freeze COCO person boxes and two sets of wrist predictions before stereo scoring."""
import argparse
import hashlib
import json
import shutil
import subprocess

from score_preview_wave import folder, root, score_views

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--wave482',action='store_true')
transfer=parser.parse_args().wave482
if transfer:
    folder=root/'dataset/wrist-patch-refiner/held-out-wave-482'
stage=folder/'person-detector'
stage.mkdir(exist_ok=True)
code=root/'motiongpt/ensemble-pilot/carry-evidence/proportions/stereo/vitpose'
shutil.copy(code/'person-detector/detect.py',stage)
shutil.copy(code/'infer.py',stage)
inputs={}
captures={}
if transfer:
    reference=folder/'inference'
    rows=json.loads((reference/'boxes.json').read_text())
    images=[(item['case'],item['view'],item['tick'],reference/'rgb'/item['path'],item['sha256']) for item in rows]
else:
    images=[]
    for build in json.loads((folder/'inventory.json').read_text()):
        cap=root/build['folder']
        previous=cap.parent/'phone-observer'
        for obs in json.loads((previous/'observations.json').read_text()):
            v,t=obs['view'],obs['tick']
            images.append((cap.parent.name,v,t,previous/f'{v}-{t:02}.jpg',obs['jpeg_sha256']))
for case,view,tick,src,digest in images:
    captures[case]=folder/case/'capture'
    assert hashlib.sha256(src.read_bytes()).hexdigest()==digest
    dst=stage/'rgb'/case/view/f'{tick:02}.jpg'
    dst.parent.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(src,dst)
    inputs[case,view,tick]=digest
remote=f'dancecoach-vision/{folder.name}-person-boxes'
py='~/DanceMotion-Kimodo-Pilot/.venv/bin/python'
subprocess.run(['rsync','-rt',str(stage/'rgb'),str(stage/'detect.py'),str(stage/'infer.py'),'llm-60:'+remote+'/'],check=True)
subprocess.run(['ssh','llm-60',f'cd {remote} && export PYTHONPATH=$HOME/dancecoach-vision/deps HF_HUB_DISABLE_PROGRESS_BARS=1 && {py} detect.py --extension jpg --expected-count 48 && {py} infer.py ../point-tracking/detector/torso/box/vitpose/model'],check=True)
for name in ('boxes.json','native.json','predictions.json'):
    subprocess.run(['scp','llm-60:'+remote+'/'+name,str(stage/name)],check=True)
manifest=json.loads((stage/'boxes.json').read_text())
detector=json.loads((stage/'native.json').read_text())
pose=json.loads((stage/'predictions.json').read_text())
assert pose['manifest_sha256']==hashlib.sha256((stage/'boxes.json').read_bytes()).hexdigest()
points={}
seen=set()
for item,det,vp in zip(manifest,detector['rows'],pose['rows'],strict=True):
    key=(item['case'],item['view'],item['tick'])
    assert key not in seen and item['sha256']==inputs[key]
    seen.add(key)
    for row in (det,vp):
        assert (row['case'],row['view'],row['tick'])==key
    persons=[p for p in det['people'] if p['score']>=.8]
    poses=vp['poses']
    assert len(persons)==len(poses)==len(item['boxes'])
    marks={'keypointrcnn':None,'vitpose':None}
    if len(persons)==1:
        marks['keypointrcnn']=persons[0]['points'][10]
        if poses[0]['scores'][10]>=.2:
            marks['vitpose']=poses[0]['points'][10]
    for model,wrist in marks.items():
        points.setdefault((key[0],model),{})[key[1:]]=wrist
assert seen==set(inputs)
scores={case+'/'+model:score_views(captures[case],marks) for (case,model),marks in points.items()}
(stage/'scores.json').write_text(json.dumps(scores,indent=2)+'\n')
for name,rows in scores.items():
    good=[r for r in rows if r['accepted']]
    print(name,len(good),'accepted;',sum(r['error_cm']<=5 for r in good),'accurate')
