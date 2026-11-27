"""Render the two-size regression trial with shared calibrated front and oblique views."""
from pathlib import Path
import argparse
import json
import subprocess
import numpy as np
from PIL import Image, ImageDraw

root = Path(__file__).resolve().parent
suite = root/'standing-set'
parser = argparse.ArgumentParser(description=__doc__)
modes = parser.add_mutually_exclusive_group()
modes.add_argument('--wave-recovery',action='store_true')
modes.add_argument('--open-arms',action='store_true')
args = parser.parse_args()
opening = args.open_arms
trial_root = suite/'candidates'/('open-arms-261125650' if opening else 'right-wave-261125483')
calibration = next((suite/'raise-right').glob('*body0.9*/blender-views/calibration-and-joints.json'))
views = json.loads(calibration.read_text())['views']
panels = []
trials = []
for scale in (.9,1.1):
    suffix = '-reach-aware-ankles' if opening else ''
    arms = 1.05 if scale==.9 else .95
    folder = trial_root/f'standing-controller-50hz-d450-arm-gravity-body{scale}-arm{arms}-scaled-gains{suffix}'
    trials.append((f'{scale:.1f}x body',folder))
if args.wave_recovery:
    source = suite/'frozen-bank-01/right-wave-261125714'
    trials = [('Original', source/'standing-controller-50hz-d450-arm-gravity-body0.9-arm1.05-scaled-gains-reach-aware-ankles'),
              ('Revised', source/'diagnostics/lumbar-high-damping/standing-controller-50hz-d700-arm-gravity-body0.9-arm1.05-scaled-gains-reach-aware-ankles')]
for label,folder in trials:
    with np.load(folder/'motion.npz') as motion:
        times = motion['time_s']
        world = motion['positions_y_up'][:,:,[0,2,1]]*[1,-1,1]
        loads = motion['ground_normal_N_left_right_other']
    for name in ('front','oblique'):
        c = views[name]
        matrix = np.array(c['projection']) @ np.array(c['world_to_camera'])
        clip = world @ matrix[:,:3].T + matrix[:,3]
        pixels = (1+clip[:,:,:2]/clip[:,:,3,None]*[1,-1])*160
        panels.append((name,label,pixels,loads))
output = root.parent/'site/6'/('two-size-open-arms.mp4' if opening else 'two-size-wave.mp4')
if args.wave_recovery:
    output = root.parent/'site/6/wave-balance-comparison.mp4'
cmd = ['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','640x704','-r','50',
       '-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(output)]
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as process:
    for i,t in enumerate(times):
        image = Image.new('RGB',(640,704),'#10191f')
        draw = ImageDraw.Draw(image)
        for j,(name,size,pixels,loads) in enumerate(panels):
            x,y = 320*(j//2),352*(j%2)
            points = [tuple(p+[x,y]) for p in pixels[i]]
            for chain in [(10,7,4,1,0,2,5,8,11),(0,3,6,9,12,15),(20,18,16,9),(9,17,19,21)]:
                draw.line([points[k] for k in chain], fill='#f1a454' if chain[-1]==21 else '#9bdccb',width=4)
            a,b = points[21]
            draw.ellipse([a-4,b-4,a+4,b+4],fill='white')
            draw.text((x+8,y+5),f'{size} | {name} | {t:.2f} s', fill='white')
            draw.text((x+8,y+324),f'Sole load   L {loads[i,0]:.0f} N   R {loads[i,1]:.0f} N',fill='white')
        process.stdin.write(image.tobytes())
    process.stdin.close()
    if process.wait():
        raise RuntimeError('Encoding failed')
