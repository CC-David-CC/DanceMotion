"""Render synchronized right-raise evidence from source and simulated joints."""
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from hold_timing import BANK, compare

SEED = 2611252102
folder = BANK / f'clearance-{SEED}'
sim = folder / 'standing-controller-50hz-d450-world-arms2x'
fps = json.loads((folder / 'generation.json').read_text())['fps']
with np.load(folder / 'motion.npz') as data:
    target = data['positions_y_up']
with np.load(sim / 'motion.npz') as data:
    replay = data['positions_y_up']
    clock = data['time_s']
times = np.arange(len(target)) / fps
common = (clock[0] <= times) & (times <= clock[-1])
target, times = target[common], times[common]
replay = np.stack([np.interp(times, clock, c) for c in replay.reshape(len(clock), -1).T], axis=1).reshape(target.shape)
stats = compare(folder, 'right')
large = ImageFont.truetype('DejaVuSans.ttf', 25)
small = ImageFont.truetype('DejaVuSans.ttf', 19)
out = BANK.parents[2] / 'site/6/right-raise-hold.mp4'
# Shared front projection and scale. Center each dancer at its initial pelvis.
poses = []
for motion in (target, replay):
    xy = motion[:, :, :2].copy()
    xy[:, :, 0] -= xy[0, 0, 0]
    poses.append(xy)
scale = min(380 / max(np.abs(x[:, :, 0]).max()*2 for x in poses),
            294 / max(np.ptp(x[:, :, 1]) for x in poses))
edges = [(0,1,4,7,10),(0,2,5,8,11),(0,3,6,9,12,15),(9,13,16,18,20),(9,14,17,19,21)]
cmd = ['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','896x464',
       '-r',str(fps),'-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(out)]
with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
    for i,t in enumerate(times):
        img = Image.new('RGB',(896,464),'#182634')
        draw = ImageDraw.Draw(img)
        for panel,(name,key,xy) in enumerate(zip(('MotionGPT target','MuJoCo replay'),('target','replay'),poses)):
            x0 = 448*panel
            pts = np.column_stack((x0+224-scale*xy[i,:,0],350-scale*(xy[i,:,1]-xy[:,:,1].min())))
            draw.text((x0+22,12),name,font=large)
            for chain in edges:
                draw.line([tuple(pts[j]) for j in chain],fill='#abbcc8',width=5)
            draw.line([tuple(pts[j]) for j in (17,19,21)],fill='#ffbc76',width=7)
            x,y = pts[21]
            draw.ellipse((x-6,y-6,x+6,y+6),fill='white')
            spans = stats[key+'_spans_s']
            draw.text((x0+22,365),'Right wrist hold' if any(a<=t<b for a,b in spans) else 'Outside measured hold',font=small)
            def timeline(s):
                return x0+22+404*(s-times[0])/(times[-1]-times[0])
            draw.line((timeline(times[0]),410,timeline(times[-1]),410),fill='#647480',width=5)
            for a,b in spans:
                draw.line((timeline(a),410,timeline(b),410),fill='#ffbc76',width=8)
            draw.line((timeline(t),399,timeline(t),421),fill='white',width=3)
        draw.text((22,431),f'Performance time {t:.2f} s',font=small)
        encoder.stdin.write(img.tobytes())
    encoder.stdin.close()
    if encoder.wait():
        raise RuntimeError('Video encoding failed')
