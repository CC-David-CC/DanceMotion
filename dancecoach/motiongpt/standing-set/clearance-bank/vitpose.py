"""Single-person studio RGB proposal and frozen ViTPose inference on llm-60."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import argparse
import numpy as np
from PIL import Image

here=Path(__file__).resolve().parent
remote='dancecoach-vision/clearance-2611252101'
native=here.parents[1]/'ensemble-pilot/carry-evidence/proportions/stereo/vitpose/infer.py'
parser=argparse.ArgumentParser()
group=parser.add_mutually_exclusive_group()
group.add_argument('--corrected-feet',action='store_true')
group.add_argument('--proportion-transfer-bank',action='store_true')
group.add_argument('--body-fov',action='store_true')
group.add_argument('--training-expansion',action='store_true')
group.add_argument("--right-retry",action="store_true")
group.add_argument("--equal-rate-retry",action="store_true")
group.add_argument('--body-transfer-retry',action='store_true')
group.add_argument('--body-transfer',action='store_true')
group.add_argument('--reserved-raises',action='store_true')
group.add_argument('--reserved-timing',action='store_true')
group.add_argument('--reserved-descent',action='store_true')
group.add_argument('--original-rig',action='store_true')
parser.add_argument('--alternate-orbit',action='store_true')
parser.add_argument('--wider-skin',action='store_true')
parser.add_argument('--full-frame',action='store_true')
args=parser.parse_args()
if args.full_frame and not args.proportion_transfer_bank:
    parser.error('--full-frame requires --proportion-transfer-bank')
if args.wider_skin and not args.proportion_transfer_bank:
    parser.error('--wider-skin requires --proportion-transfer-bank')
if args.alternate_orbit and not args.proportion_transfer_bank:
    parser.error('--alternate-orbit requires --proportion-transfer-bank')
if args.proportion_transfer_bank:
    here=here.parent/'proportion-transfer-bank/camera-test'
    remote='dancecoach-vision/proportion-transfer-raise-261126202'
    if args.alternate_orbit:
        here=here.with_name('camera-test-rotated')
        remote+='-rotated'
    if args.wider_skin:
        here=here.with_name(here.name+'-wider')
        remote+='-wider'
if args.body_fov:
    here=here/'body-fov'
    remote+='-body-fov'
if args.training_expansion:
    here=here/'raise-training-expansion'
    remote+='-raise-training-expansion'
if args.original_rig:
    here=here/'reserved-raises/original-rig'
    remote+='-original-rig'
if args.reserved_descent:
    here=here/'reserved-raises/descent'
    remote+='-reserved-descent'
if args.reserved_timing:
    here=here/'reserved-raises/timing'
    remote+='-reserved-timing'
if args.reserved_raises:
    here=here/'reserved-raises'
    remote+='-reserved-raises'
if args.equal_rate_retry:
    here=here/"right-retry/equal-rate"
    remote+="-right-retry-equal-rate"
if args.right_retry:
    here=here/"right-retry"
    remote+="-right-retry"
if args.body_transfer_retry:
    here=here/'body-transfer-retry'
    remote+='-body-transfer-retry'
if args.body_transfer:
    here=here/'body-transfer'
    remote+='-body-transfer'
if args.corrected_feet:
    here=here.parent/'proportion-transfer-bank/corrected-feet'
    remote='dancecoach-vision/proportion-transfer-fitted-261126202'
output=here
if args.full_frame:
    output=here/'full-frame'
    output.mkdir(exist_ok=True)
    remote+='-full-frame'
if args.corrected_feet:
    shots=json.loads((here/'capture/scene.json').read_text())['shots']
    mapping={f"{s['view']}-{s['tick']:04d}.png":dict(clip='.',view=s['view'],tick=s['tick']) for s in shots}
    (here/'images.json').write_text(json.dumps(mapping,indent=2))
else:
    mapping=json.loads((here/'images.json').read_text())
with tempfile.TemporaryDirectory() as tmp:
    stage=Path(tmp);(stage/'rgb').mkdir()
    rows=[]
    for name,meta in mapping.items():
        path=here/meta['clip']/'capture'/meta['view']/f"{meta['tick']:04d}.png"
        rgb=np.array(Image.open(path).convert('RGB'),int)
        r,g,b=rgb.transpose(2,0,1)
        yy,xx=np.where((r-g>22)&(r-b>15))
        boxes=[]
        if args.full_frame:
            height,width=rgb.shape[:2]
            boxes=[[0,0,width,height]]
        elif len(xx)>100:
            x0,x1=np.percentile(xx,[.5,99.5]);y0,y1=np.percentile(yy,[.5,99.5])
            w=x1-x0;h=y1-y0
            boxes=[[x0-.12*w,y0-.12*h,w*1.24,h*1.24]]
        shutil.copyfile(path,stage/'rgb'/name)
        rows.append(dict(case=name,view='rgb',tick=0,path=name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),boxes=boxes))
    shutil.copyfile(native,stage/'infer.py')
    (stage/'boxes.json').write_text(json.dumps(rows))
    if args.proportion_transfer_bank or args.corrected_feet:
        shutil.copyfile(stage/'boxes.json',output/'vitpose-inputs.json')
    subprocess.run(['rsync','-a',str(stage)+'/',f'llm-60:{remote}/'],check=True)
    subprocess.run(['ssh','llm-60',f'cd {remote} && PYTHONPATH=$HOME/dancecoach-vision/deps ~/DanceMotion-Kimodo-Pilot/.venv/bin/python infer.py ../point-tracking/detector/torso/box/vitpose/model'],check=True)
    subprocess.run(['scp',f'llm-60:{remote}/predictions.json',output/'vitpose-native.json'],check=True)
data=json.loads((output/'vitpose-native.json').read_text())
names=['left_shoulder','right_shoulder','left_elbow','right_elbow','left_wrist','right_wrist']
converted={r['case']:[{k:p['points'][i] for i,k in enumerate(names,5) if p['scores'][i]>=.2}
                       for p in r['poses']] for r in data['rows']}
assert set(converted)==set(mapping)
(output/'vitpose-predictions.json').write_text(json.dumps(dict(rows=converted)))
