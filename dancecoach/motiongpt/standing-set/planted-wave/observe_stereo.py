"""Run frozen ViTPose on two isolated RGB folders using foreground boxes."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image

here = Path(__file__).resolve().parent
root = here.parents[1]
views, = (here/'composed-half-speed').glob('*body1.1*/blender-views')
remote = 'dancecoach-vision/planted-wave-half-stereo'
output = here/'composed-half-speed'
with tempfile.TemporaryDirectory() as temporary:
    stage = Path(temporary)
    (stage/'rgb').mkdir()
    rows = []
    for view in ('front','oblique'):
        for tick, path in enumerate(sorted((views/view).glob('rgb-*.png'))):
            with Image.open(path) as im:
                rgb = np.asarray(im.convert('RGB'), dtype=int)
            y,x = np.where(abs(rgb-rgb[0,0]).max(axis=2)>12)
            width, height = np.ptp(x)+1, np.ptp(y)+1
            box = [float(x.min()-.1*width), float(y.min()-.1*height), 1.2*width, 1.2*height]
            name = view+'-'+path.name
            shutil.copyfile(path, stage/'rgb'/name)
            rows.append(dict(case=name, view=view, tick=tick, path=name, boxes=[box],
                             sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    assert len(rows)==914
    (stage/'boxes.json').write_text(json.dumps(rows))
    shutil.copyfile(stage/'boxes.json',output/'vitpose-inputs.json')
    shutil.copyfile(root/'ensemble-pilot/carry-evidence/proportions/stereo/vitpose/infer.py', stage/'infer.py')
    subprocess.run(['rsync','-a',str(stage)+'/',f'llm-60:{remote}/'],check=True)
    subprocess.run(['ssh','llm-60',f'cd {remote} && PYTHONPATH=$HOME/dancecoach-vision/deps ~/DanceMotion-Kimodo-Pilot/.venv/bin/python infer.py ../point-tracking/detector/torso/box/vitpose/model'],check=True)
    subprocess.run(['scp',f'llm-60:{remote}/predictions.json',output/'vitpose-native.json'],check=True)
