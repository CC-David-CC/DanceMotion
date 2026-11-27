"""Render actual joint trajectories alongside measured shoe loads for each controller."""
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

root = Path(__file__).resolve().parent
rows = json.loads((root/'authored-results.json').read_text())
out = root.parents[2]/'site/6/double-support-transfer.mp4'
font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 16)
chains = [(10,7,4,1,0,2,5,8,11),(0,3,6,9,12,15),(9,16,18,20),(9,17,19,21)]
cmd = ['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','800x420',
       '-r','50','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(out)]
with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
    for side in ('left','right'):
        panels = []
        for row in rows:
            if row['scale'] != 1 or row['side'] != side:
                continue
            with np.load(root/row['trial']/'motion.npz') as a:
                panels.append((row, a['positions_y_up'], a['ground_normal_N_left_right_other'], a['time_s']))
        assert len(panels) == 2
        np.testing.assert_array_equal(panels[0][3], panels[1][3])
        for i, t in enumerate(panels[0][3]):
            image = Image.new('RGB',(800,420),'#10191f')
            draw = ImageDraw.Draw(image)
            draw.text((12,8),f'Weight shift toward {side}   {t:.2f} s',font=font)
            for j,(row,poses,loads,_) in enumerate(panels):
                x = 400*j
                name = 'Track leg angles' if row['source_leg_targets'] else 'Neutral leg targets'
                draw.text((x+12,40),name,font=font)
                points = np.column_stack((x+200+poses[i,:,0]*132,320-poses[i,:,1]*132)).astype(int)
                for chain in chains:
                    draw.line([tuple(points[k]) for k in chain],fill='#8dd9d2',width=4)
                for k,label in enumerate(('Left shoe','Right shoe','Other')):
                    force = loads[i,k]
                    y = 329+26*k
                    draw.text((x+12,y),f'{label}  {force:.0f} N',font=font)
                    draw.rectangle((x+161,y+6,x+161+min(220,force*.28),y+12),
                                   fill='#e39466' if k==2 else '#68c9ba')
            encoder.stdin.write(image.tobytes())
    encoder.stdin.close()
    if encoder.wait():
        raise RuntimeError('Video encoding failed')
