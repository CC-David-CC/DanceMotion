"""Apply the original wave observer's foreground boxes and frozen ViTPose checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image

parser=argparse.ArgumentParser()
parser.add_argument('--moving',action='store_true')
args=parser.parse_args()
view='moving' if args.moving else 'opposite'
out=Path(__file__).resolve().parent
if args.moving:
    out=out.parent/'moving-companion'
root=out.parents[2]
rows=[]
for tick in json.loads((out/'camera.json').read_text())['ticks']:
    p=out/'rgb'/f'{view}-{tick:04}.png'
    with Image.open(p) as im:
        a=np.array(im.convert('RGB'),int)
    assert a.shape==(320,320,3)
    y,x=np.where(abs(a-a[0,0]).max(axis=2)>12)
    w,h=np.ptp(x)+1,np.ptp(y)+1
    rows.append(dict(case=p.name,view=view,tick=tick,path=p.name,
                     boxes=[[x.min()-.1*w,y.min()-.1*h,1.2*w,1.2*h]],sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
(out/'boxes.json').write_text(json.dumps(rows))
remote='dancecoach-vision/planted-wave-'+view
subprocess.run(['ssh','llm-60','mkdir -p '+remote],check=True)
infer=root/'ensemble-pilot/carry-evidence/proportions/stereo/vitpose/infer.py'
subprocess.run(['rsync','-a',str(out/'rgb'),str(out/'boxes.json'),str(infer),'llm-60:'+remote+'/'],check=True)
subprocess.run(['ssh','llm-60',f'cd {remote} && PYTHONPATH=$HOME/dancecoach-vision/deps ~/DanceMotion-Kimodo-Pilot/.venv/bin/python infer.py ../point-tracking/detector/torso/box/vitpose/model'],check=True)
subprocess.run(['scp','llm-60:'+remote+'/predictions.json',str(out/'predictions.json')],check=True)
