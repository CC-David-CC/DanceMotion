"""Export recovered moving-view pixels and timestamps for the streaming replay."""
import json
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[2]
for name in ('right','left'):
    with np.load(root/f'evidence/page8/{name}-session.npz') as data:
        pixels = data['moving_pixels']
        above = pixels[:,:2,1] - pixels[:,2:,1]
        rows = [dict(frame=int(frame), capture_s=round(float(t),2), available_s=round(float(t)+.06,2),
                     left_px=round(float(h[0]),1), right_px=round(float(h[1]),1))
                for frame,t,h in zip(data['frame'],data['time_s'],above)]
    (root/f'site/9/{name}.json').write_text(json.dumps(rows,separators=(',',':')))
