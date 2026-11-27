"""Render the two rehearsal views with per-exposure ankle visibility evidence."""
from pathlib import Path
import subprocess
import json

import numpy as np
from PIL import Image, ImageDraw

root = Path(__file__).resolve().parent
folder = root/'261140086-0/mri-small/rehearsal'
views = ['Handheld','LowDolly']
with np.load(folder/'shoe-surfaces.npz') as z:
    ok = z['local_weight'][:, [z['cameras'].tolist().index(v) for v in views], z['joints'].tolist().index('left_ankle')] >= .5
meta = json.loads((folder.parent/'motion-check.json').read_text())
joint = meta['joint_names'].index('left_ankle')
rows = {(r['tick'],r['camera']): r for r in json.loads((folder/'capture-50hz.json').read_text())}
output = root/'rehearsal-ankle-pair.mp4'
cmd = ['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','768x336','-r','50','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(output)]
assert ok.shape==(501,2)
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as encoder:
    for tick, status in enumerate(ok):
        canvas = Image.new('RGB',(768,336))
        draw = ImageDraw.Draw(canvas)
        for view,(camera,visible) in enumerate(zip(views,status)):
            row = rows[tick,camera]
            with Image.open(folder/row['image']) as frame:
                canvas.paste(frame,(384*view,0))
            x,y = row['joints_px'][joint]
            x += 384*view
            color = 'cyan' if visible else 'orange'
            draw.ellipse((x-7,y-7,x+7,y+7),outline=color,width=2)
            draw.text((384*view+6,291),camera+'   '+('Foot surface' if visible else 'Foot surface obscured'),fill=color)
        draw.text((6,314),f'{tick/50:.2f} s    Left ankle    '+('Two clear views' if all(status) else 'Insufficient clear views for stereo'), fill='white')
        encoder.stdin.write(canvas.tobytes())
    encoder.stdin.close()
    if encoder.wait():
        raise RuntimeError('Video encoding failed')
