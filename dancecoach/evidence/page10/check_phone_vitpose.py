"""Evaluate frozen ViTPose on actual sender JPEGs and a reflected inference pass."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image

here = Path(__file__).resolve().parent
root = here.parents[1]
archive = here/'phone-camera-rotation'
parser = argparse.ArgumentParser()
group = parser.add_mutually_exclusive_group()
group.add_argument('--body-transfer', dest='transfer', action='store_const', const='body-transfer')
group.add_argument('--open-arms', dest='transfer', action='store_const', const='open-arms-transfer')
group.add_argument('--open-arms-5hz', dest='transfer', action='store_const', const='open-arms-5hz')
transfer = parser.parse_args().transfer
if transfer:
    archive = archive/transfer
out = archive/'vitpose'
out.mkdir(exist_ok=True,parents=True)
bank = root/'motiongpt/standing-set/clearance-bank/reserved-raises'
remote = 'dancecoach-vision/phone-rotation-vitpose'
native = root/'motiongpt/ensemble-pilot/carry-evidence/proportions/stereo/vitpose/infer.py'

def load(path):
    return json.loads(path.read_text())

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

if transfer:
    from selenium import webdriver
    from selenium.webdriver.chrome.service import Service
    from phone_frame_encoder import encode_phone_frame
    folder = bank.parent/transfer
    options = webdriver.ChromeOptions()
    options.add_argument('--headless=new')
    options.add_argument('--no-sandbox')
    previous = {r['sha256'] for r in load(bank/'results.json')}
    trained = set(np.load(bank.parent/'vitpose-fusion.npz')['source_hashes'].tolist())
    with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'), options=options) as browser:
        browser.get('about:blank')
        for key, frame in load(folder/'images.json').items():
            capture = folder/frame['clip']/'capture'
            source_hash = load(capture/'scene.json')['source']['source_sha256']
            assert source_hash not in previous | trained
            path = capture/frame['view']/f"{frame['tick']:04}.png"
            (archive/(key+'.jpg')).write_bytes(encode_phone_frame(browser,path))
    remote += '-'+transfer

with tempfile.TemporaryDirectory() as temp:
    stage = Path(temp)
    (stage/'rgb').mkdir()
    manifest = []
    for file in sorted(archive.glob('*.jpg')):
        key = file.stem
        with Image.open(file) as im:
            rgb = im.convert('RGB')
        assert rgb.size == (480,360)
        r,g,b = np.asarray(rgb,dtype=int).transpose(2,0,1)
        y,x = np.where((r-g>22)&(r-b>15))
        assert len(x)>100
        x0,x1 = np.percentile(x,[.5,99.5])
        y0,y1 = np.percentile(y,[.5,99.5])
        w,h = x1-x0,y1-y0
        box = [x0-.12*w,y0-.12*h,1.24*w,1.24*h]
        for view in ('direct','reflected'):
            path = stage/'rgb'/(file.name if view=='direct' else key+'-flipped.png')
            proposal = box.copy()
            if view=='direct':
                shutil.copyfile(file,path)
            else:
                rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(path)
                proposal[0] = rgb.width-1-(box[0]+box[2])
            manifest.append(dict(case=key,view=view,tick=0,path=path.name,sha256=digest(path),boxes=[proposal]))
    assert len(manifest)==(2*len(load(folder/'images.json')) if transfer else 192)
    (stage/'boxes.json').write_text(json.dumps(manifest))
    shutil.copyfile(stage/'boxes.json',out/'boxes.json')
    shutil.copyfile(native,stage/'infer.py')
    subprocess.run(['rsync','-rt',str(stage)+'/','llm-60:'+remote+'/'],check=True)
    subprocess.run(['ssh','llm-60',f'cd {remote} && PYTHONPATH=$HOME/dancecoach-vision/deps ~/DanceMotion-Kimodo-Pilot/.venv/bin/python infer.py ../point-tracking/detector/torso/box/vitpose/model'],check=True)
    subprocess.run(['scp','llm-60:'+remote+'/predictions.json',out/'frozen.json'],check=True)

result = load(out/'frozen.json')
assert result['manifest_sha256']==digest(out/'boxes.json')
assert result['model_hashes']==load(bank/'vitpose-native.json')['model_hashes']
if transfer:
    raise SystemExit(0)
images = {(r['case'],r['view']):r['poses'] for r in result['rows']}
rows = []
for ref in load(bank/'view-change.json')['rows']:
    for layout,folder in [('original',bank/'original-rig'),('rotated',bank)]:
        key = ref[layout]['image_key']
        m = load(folder/'images.json')[key]
        target = .75*np.load(folder/m['clip']/'capture'/(m['view']+'-targets.npy'))[m['tick'],0]-.125
        side = int(ref['side']=='right')
        row = dict(key=key,layout=layout,clip=m['clip'],view=m['view'],tick=m['tick'],side=ref['side'],
                   reference=ref[layout]['reference'])
        for view in ('direct','reflected'):
            person, = images[key,view]
            indices = np.array([5,7,9])+(1-side if view=='reflected' else side)
            arm = np.array(person['points'])[indices]
            if view=='reflected':
                arm[:,0] = 479-arm[:,0]
            distance = np.linalg.norm(np.diff(arm,axis=0),axis=1)
            available = (min(np.array(person['scores'])[indices])>=.2 and min(distance)>=2 and
                         np.all((arm>=0)&(arm<[480,360])))
            row[view] = None
            if available:
                row[view] = dict(height=float((arm[0,1]-arm[2,1])/distance.sum()),
                                 wrist=arm[-1].tolist())
        rows.append(row)
        for view in ('direct','reflected'):
            value = row[view]
            if value:
                d = np.linalg.norm(target[[20+side,21-side]]-value['wrist'],axis=1)
                value.update(nearer_correct_side=bool(d[0]<d[1]),wrist_error_px=float(d[0]))
summary = {}
for method in ('direct','reflected'):
    reported = [r for r in rows if r[method]]
    raised = [r for r in reported if r['reference']>0 and r[method]['height']>0 and r[method]['nearer_correct_side']]
    summary[method] = dict(reported=len(reported),raised_possible=sum(r['reference']>0 for r in rows),
                           raised_identified=len(raised),false_raised=sum(r['reference']<=0 and r[method]['height']>0 for r in reported),
                           median_wrist_error_px=float(np.median([r[method]['wrist_error_px'] for r in reported])))
(out/'scores.json').write_text(json.dumps(dict(summary=summary,rows=rows),indent=2)+'\n')
print(summary)

# Show the same left raise from both original cameras at its sampled orbit-view peak.
from PIL import ImageDraw, ImageFont

peak = max((r for r in rows if r['side']=='left' and r['layout']=='original' and r['view']=='orbit'),
           key=lambda r:r['reference'])
panel = Image.new('RGB',(720,350),'#18222a')
draw = ImageDraw.Draw(panel)
font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
for i, view in enumerate(('front','orbit')):
    row, = [r for r in rows if all(r[k]==peak[k] for k in ('clip','tick','layout','side')) and r['view']==view]
    with Image.open(archive/(row['key']+'.jpg')) as im:
        image = im.convert('RGB')
    ink = ImageDraw.Draw(image)
    truth = .75*np.load(bank/'original-rig'/row['clip']/'capture'/(view+'-targets.npy'))[row['tick'],0,20]-.125
    x,y = truth
    ink.ellipse((x-6,y-6,x+6,y+6),outline='cyan',width=2)
    x,y = row['direct']['wrist']
    ink.line((x-5,y,x+5,y),fill='yellow',width=2)
    ink.line((x,y-5,x,y+5),fill='yellow',width=2)
    panel.paste(image.crop((60,40,420,330)), (i*360,0))
    draw.text((i*360+8,296),view.capitalize()+' camera · left wrist',font=font)
    draw.text((i*360+8,322),f"Reference {row['reference']:+.2f}    Model {row['direct']['height']:+.2f}",font=font)
panel.save(root/'site/10/wrist-track/phone-jpeg-left-raise.png')
