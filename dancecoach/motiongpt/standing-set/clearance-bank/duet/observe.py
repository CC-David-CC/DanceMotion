"""Run ViTPose on both studio color crops with no reference joints in the GPU input."""
from pathlib import Path
import json
import hashlib
import tempfile
import shutil
import subprocess
import numpy as np
from PIL import Image
here=Path(__file__).resolve().parent
src=here/'capture'
remote='dancecoach-vision/clearance-duet-2107'
native=here.parents[2]/'ensemble-pilot/carry-evidence/proportions/stereo/vitpose/infer.py'
with tempfile.TemporaryDirectory() as tmp:
    stage=Path(tmp)
    (stage/'rgb').mkdir()
    rows=[]
    for path in sorted(src.glob('*/*.png')):
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        name=digest+'.png'
        rgb=np.array(Image.open(path).convert('RGB'),int)
        r,g,b=rgb.transpose(2,0,1)
        boxes=[]
        for mask in ((r-g>22)&(r-b>15),(g-r>22)&(g-b>15)):
            yy,xx=np.where(mask)
            if len(xx)<=100:
                continue
            x0,x1=np.percentile(xx,[.5,99.5]);y0,y1=np.percentile(yy,[.5,99.5])
            w=x1-x0;h=y1-y0
            boxes.append([x0-.12*w,y0-.12*h,w*1.24,h*1.24])
        shutil.copyfile(path,stage/'rgb'/name)
        rows.append(dict(case='duet',view=path.parent.name,tick=int(path.stem),path=name,sha256=digest,boxes=boxes))
    assert len(rows)==54
    shutil.copyfile(native,stage/'infer.py')
    (stage/'boxes.json').write_text(json.dumps(rows))
    shutil.copyfile(stage/'boxes.json',here/'boxes.json')
    subprocess.run(['rsync','-a',str(stage)+'/',f'llm-60:{remote}/'],check=True)
    subprocess.run(['ssh','llm-60',f'cd {remote} && HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONPATH=$HOME/dancecoach-vision/deps ~/DanceMotion-Kimodo-Pilot/.venv/bin/python infer.py ../point-tracking/detector/torso/box/vitpose/model'],check=True)
    subprocess.run(['scp',f'llm-60:{remote}/predictions.json',here/'predictions.json'],check=True)
