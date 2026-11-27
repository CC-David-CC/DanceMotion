"""Screen the frontal panel of the public skeleton render for raised distal markers."""
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np


clip = Path('/input.mp4')
raw = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', clip, '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-'])
frames = np.frombuffer(raw, np.uint8).reshape(-1, 320, 640, 3)
samples = []
for frame in frames:
    front = frame[:, :320].astype(int)
    neutral = (front.min(2) > 130) & (np.ptp(front, axis=2) < 25)
    remaining = set(zip(*np.where(neutral)))
    dots = []
    while remaining:
        pending = [remaining.pop()]
        component = []
        while pending:
            y, x = pending.pop()
            component.append((y, x))
            for neighbor in ((y-1,x), (y+1,x), (y,x-1), (y,x+1)):
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    pending.append(neighbor)
        if 4 <= len(component) < 100:
            y, x = np.mean(component, axis=0)
            dots.append((x, y))
    head_x, head_y = min(dots, key=lambda pt: pt[1])
    row = []
    for direction in (-1, 1):
        candidates = [(direction*(x-head_x), y) for x,y in dots]
        shoulder = [y for dx,y in candidates if 18 <= dx <= 34 and 25 <= y-head_y <= 45]
        distal = [y for dx,y in candidates if dx >= 38]
        row.append(float(np.median(shoulder)-min(distal)) if shoulder and distal else None)
    samples.append(row)
events = []
for side, values in zip(('right','left'), zip(*samples)):
    mask = [v is not None and v > 0 for v in values]
    edges = np.diff(np.r_[0, mask, 0])
    for a,b in zip(np.where(edges==1)[0],np.where(edges==-1)[0]):
        if b-a >= 3:
            events.append(dict(side=side, start_s=a/20, end_s=b/20, peak_px=max(values[a:b])))
print(json.dumps(dict(input_sha256=hashlib.sha256(clip.read_bytes()).hexdigest(), events=events,
                      method='Front view, 320 px at 20 Hz, neutral distal joint marker above estimated shoulder for three or more frames; distal marker identity ambiguous.', samples=samples)))
