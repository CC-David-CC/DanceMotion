"""Show native-speed target and free-root realizations on the same clock."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

here = Path(__file__).resolve().parent
root = here.parents[1]
folder = here/('composed-third-speed' if '--third-speed' in sys.argv else 'composed-half-speed' if '--half-speed' in sys.argv else 'composed')
if '--hold-first' in sys.argv:
    folder = here/'composed-held-first'
report = json.loads((folder/'results.json').read_text())
with np.load(folder/'motion.npz') as archive:
    target = archive['positions_y_up']
columns = []
for row in report['trials']:
    with np.load(root/row['trial']/'motion.npz') as a:
        columns.append((row['build'].capitalize(), a['positions_y_up'], a['time_s']))
times = columns[0][2]
np.testing.assert_array_equal(times, columns[1][2])
# Sample the 20 Hz source on the saved simulation clock.
target_frames = np.minimum(times*20, len(target)-1)
lo = target_frames.astype(int)
blend = (target_frames-lo)[:, None, None]
target = target[lo]*(1-blend) + target[np.minimum(lo+1,len(target)-1)]*blend
columns.insert(0, ('Composed target', target, times))
output = root.parent/'site/6'/(folder.name+'-wave.mp4')
font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 16)
encoder = subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s','900x390',
                            '-r','50','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(output)],stdin=subprocess.PIPE)
for i, t in enumerate(times):
    image = Image.new('RGB',(900,390),'#111923')
    draw = ImageDraw.Draw(image)
    for k,(name,poses,_) in enumerate(columns):
        origin = poses[0,0,0]
        pose = poses[i]
        lateral = poses[0,2,0]-poses[0,1,0]
        xy = [(k*300+150+(x-origin)*np.sign(lateral)*145, 323-y*145) for x,y,_ in pose]
        for chain in ((10,7,4,1,0,2,5,8,11),(0,3,6,9,12,15),(9,16,18,20),(9,17,19,21)):
            draw.line([xy[j] for j in chain], fill='#ffb276' if chain[-1]==21 else '#9ad4d3',width=4)
        drift = np.linalg.norm((pose[10:12]-poses[0,10:12])[:,[0,2]],axis=1)*100
        draw.text((300*k+12,12),name, font=font)
        draw.text((300*k+12,344),f'Toe travel from start (cm)\nLeft {drift[0]:.1f}   Right {drift[1]:.1f}',font=font)
    draw.text((12,40),f'{t:.2f} s',font=font)
    hold = report.get('target_hold')
    if hold and hold['start_s'] <= t < hold['start_s'] + hold['extra_s']:
        draw.text((12,64),'Target held',fill='#ffb276',font=font)
    encoder.stdin.write(image.tobytes())
encoder.stdin.close()
assert encoder.wait()==0
