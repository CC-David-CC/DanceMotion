"""Replay both body builds and camera views with the exact benchmark measurements."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

here = Path(__file__).resolve().parent
root = here.parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--length-checked',action='store_true')
parser.add_argument('--sized-wave', action='store_true')
args=parser.parse_args()
checked=args.length_checked or args.sized_wave
name='rgb-reach-length-checked.json' if checked else 'rgb-reach-size.json'
if args.sized_wave:
    name='rgb-reach-length-checked-sized-wave.json'
report=json.loads((here/'stereo-wrist'/name).read_text())
pixels_name='arm-paired-patch-predictions.npz' if checked else 'arm-size-predictions.npz'
runs = []
for name, row in report['trials'].items():
    source = 'candidates/right-wave-261125451' if args.sized_wave else 'raise-right'
    clip = root/'motiongpt/standing-set'/source/name
    capture = clip/'blender-views'
    cal = json.loads((capture/'calibration-and-joints.json').read_text())
    with np.load(capture/'size-test'/pixels_name) as archive:
        pixels = {v: archive[v+'_pixels'] for v in ('front','oblique')}
    metadata = json.loads((clip/'report.json').read_text())
    runs.append((capture, row['samples'], cal['views'], pixels, metadata))
font = ImageFont.truetype('DejaVuSans.ttf',17)
out = root/'site/6'/('two-size-reach-refined.mp4' if checked else 'two-size-reach.mp4')
if args.sized_wave:
    out=root/'site/6/two-size-wave-tracking.mp4'
assert len(runs)==2 and len(runs[0][1])==len(runs[1][1])
with subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pixel_format','rgb24','-video_size','640x780',
                       '-framerate','5','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],
                      stdin=subprocess.PIPE) as writer:
    for i in range(len(runs[0][1])):
        image = Image.new('RGB',(640,780),'#151a21')
        draw = ImageDraw.Draw(image)
        draw.text((10,6),'Right-arm reach    •    front and oblique    •    '+f'{i/5:.1f} s',font=font)
        draw.text((10,32),'Cyan rings = projected truth     Yellow dots = RGB predictions',font=font)
        for r,(capture,samples,views,pixels,metadata) in enumerate(runs):
            y = 60+r*360
            sample = samples[i]
            frame = sample['frame_index']
            est = sample['estimate_percent']
            measurement = 'unavailable' if est is None else f'{est:.1f}%'
            draw.text((10,y),f"{metadata['body_scale']}× body    •    simulated {sample['truth_percent']:.1f}%    •    estimated {measurement}",font=font)
            for col,view in enumerate(('front','oblique')):
                tile = Image.open(capture/'size-test'/view/f'frame-{frame+1:04}.png').convert('RGB')
                overlay = ImageDraw.Draw(tile)
                for j,(px,py) in zip((17,19,21),pixels[view][i]):
                    x,z = views[view]['pixels'][frame][j]
                    overlay.ellipse((x-5,z-5,x+5,z+5),outline='#61e6ef',width=2)
                    overlay.ellipse((px-2,py-2,px+2,py+2),fill='#ffcd49')
                image.paste(tile,(320*col,y+26))
        writer.stdin.write(image.tobytes())
    writer.stdin.close()
    if writer.wait():
        raise RuntimeError('Encoding failed')
