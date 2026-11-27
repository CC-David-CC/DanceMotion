"""Run pose inference on held person boxes, then evaluate temporal identity continuity."""
from pathlib import Path
import hashlib,json,subprocess
from collections import Counter
import numpy as np
from freeze import here,root,read,torsos
from box_assignment import box_assignment
from reference_assignment import reference_assignment

out=here/'hold1s'
out.mkdir(exist_ok=True)
info={'travel':('travel/inputs.json','travel-scenes/travel-two'),
      'orbit':('crossing/dense-inputs.json','crossing-scenes/orbit-two')}
times={(case,r['view'],r['tick']):r['time_s'] for case,(path,_) in info.items() for r in read(root/path)}
last={}
manifest=[]
donors={}
for item in read(here/'boxes.json'):
    case,view,tick=(item[k] for k in ('case','view','tick'))
    stream=(case,view)
    boxes=item['boxes']
    if len(boxes)==1:
        last[stream]=item
    elif boxes:
        last.pop(stream,None)
    elif stream in last:
        donor=last[stream]
        dt=times[case,view,tick]-times[case,view,donor['tick']]
        assert dt>0
        if dt>1:continue
        path=root/info[case][1]/'blender-shared'/view/Path(item['path']).name
        assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256']
        link=out/'rgb'/item['path']
        link.parent.mkdir(exist_ok=True,parents=True)
        if not link.exists():link.symlink_to(path)
        donors[case,view,tick]=donor
        manifest.append(dict(item,boxes=donor['boxes'],donor_tick=donor['tick'],age_s=dt))
(out/'boxes.json').write_text(json.dumps(manifest)+'\n')
remote='dancecoach-vision/crossing-held-box-1s'
subprocess.run(['rsync','-rtL',str(out/'rgb'),str(out/'boxes.json'),str(here.parent/'infer.py'),'llm-60:'+remote+'/'],check=True)
subprocess.run(['ssh','llm-60',f'cd {remote} && PYTHONPATH=$HOME/dancecoach-vision/deps HF_HUB_DISABLE_PROGRESS_BARS=1 ~/DanceMotion-Kimodo-Pilot/.venv/bin/python infer.py ../point-tracking/detector/torso/box/vitpose/model'],check=True)
subprocess.run(['scp',f'llm-60:{remote}/predictions.json',str(out/'predictions.json')],check=True)
frozen=read(out/'predictions.json')
assert frozen['manifest_sha256']==hashlib.sha256((out/'boxes.json').read_bytes()).hexdigest()
prior=read(here/'predictions.json')
assert prior['model_hashes']==frozen['model_hashes']
key=lambda r:tuple(r[k] for k in ('case','view','tick'))
prior={key(r):r for r in prior['rows']}
results=[]
for row,item in zip(frozen['rows'],manifest,strict=True):
    case,view,tick=key(item)
    assert key(row)==key(item)
    donor=donors[case,view,tick]
    cap=root/info[case][1]/'blender-shared'
    names=read(cap/'report.json')['joints']
    with np.load(cap/(view+'.npz')) as archive:
        before,after=archive['uv_px'][[donor['tick'],tick]]
    def torso_id(obs,uv):
        return reference_assignment(torsos(obs),uv,names)[0].get(0)
    donor_id=torso_id(prior[key(donor)],before)
    current_id=torso_id(row,after)
    results.append(dict(case=case,view=view,tick=tick,donor_tick=donor['tick'],age_s=item['age_s'],
        donor_box_id=box_assignment(item['boxes'],before).get(0),current_box_id=box_assignment(item['boxes'],after).get(0),
        donor_torso_id=donor_id,current_torso_id=current_id,
        outcome='unresolved' if None in (donor_id,current_id) else 'same' if donor_id==current_id else 'switched'))
(out/'identity-scores.json').write_text(json.dumps(results,indent=2)+'\n')
print(Counter(r['outcome'] for r in results))
# Preserve a directly inspectable example of the first change of torso assignment.
from PIL import Image,ImageDraw,ImageFont
example=next((r for r in results if r['outcome']=='switched'),None)
if example:
    case,view,tick=key(example)
    donor=donors[case,view,tick]
    current=next(r for r in frozen['rows'] if key(r)==key(example))
    sheet=Image.new('RGB',(1280,534),'#182029')
    draw=ImageDraw.Draw(sheet)
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18)
    for i,(obs,identity) in enumerate([(prior[key(donor)],example['donor_torso_id']),(current,example['current_torso_id'])]):
        t=obs['tick']
        path=root/info[case][1]/'blender-shared'/view/f'{t:04}.png'
        with Image.open(path) as image:
            assert image.size==(640,480)
            sheet.paste(image,(640*i,0))
        x,y,w,h=donor['boxes'][0]
        draw.rectangle((x+i*640,y,x+w+i*640,y+h),outline='yellow',width=2)
        for px,py in torsos(obs)[0].values():
            draw.ellipse((px-4+i*640,py-4,px+4+i*640,py+4),fill='cyan')
        draw.text((640*i+8,484),f'Frame {t}   |   torso matched dancer {identity+1}',font=font)
        draw.text((640*i+8,507),'Yellow: person box     Cyan: estimated shoulders and hips',font=font)
    sheet.save(out/'first-switch.jpg',quality=94)
