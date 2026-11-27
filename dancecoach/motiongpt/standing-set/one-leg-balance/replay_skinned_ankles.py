"""Show calibrated camera estimates and withheld ankle-height differences at 5 Hz."""
import json
import subprocess
from PIL import Image,ImageDraw,ImageFont
from score import here

import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--tracked',action='store_true')
parser.add_argument('--trained',action='store_true')
parser.add_argument('--scale',choices=('0.85','1','1.15'),default='1')
args=parser.parse_args()
trained=args.trained
scale_prefix='' if args.scale=='1' else f'scale-{args.scale}-'
prefix=scale_prefix+('tracked' if args.tracked else 'trained' if trained else 'skinned')
preds=json.loads((here/f'{prefix}-recovery-ankle-predictions.json').read_text())
pred={(p['stream'],p['frame']):p['ankles'] for p in preds['records']}
scores=json.loads((here/f'{prefix}-recovery-rgb-evaluation.json').read_text())
site=here.parents[2]/'site/6'
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15)
for streams,trial in zip(('AB','CD'),scores['trials'],strict=True):
    side=trial['stance']
    root=here/f'balance-{side}-{args.scale}-views'
    views=json.loads((root/'blender-views/calibration-and-joints.json').read_text())['views']
    out=site/(scale_prefix+('tracked-' if args.tracked else 'trained-' if trained else '')+f'ankle-observer-{side}.mp4')
    cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','640x400','-r','5',
         '-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(out)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc:
        for row in trial['records']:
            f=row['frame']
            image=Image.new('RGB',(640,400),'#10191f')
            draw=ImageDraw.Draw(image)
            for j,(stream,view) in enumerate(zip(streams,('front','oblique'))):
                x0=j*320
                with Image.open(root/f'skinned-views/{view}/frame-{f:04d}.png') as frame:
                    image.paste(frame,(x0,0))
                for ankle,p in enumerate(pred[stream,f]):
                    x,y=views[view]['pixels'][f-1][ankle+7]
                    draw.ellipse((x0+x-4,y-4,x0+x+4,y+4),outline='#5be1e4',width=2)
                    if p is not None:
                        x,y=p
                        draw.line((x0+x-4,y,x0+x+4,y),fill='#ffdb60',width=2)
                        draw.line((x0+x,y-4,x0+x,y+4),fill='#ffdb60',width=2)
                draw.text((x0+6,4),view,font=font)
            estimate=row['estimate_m']
            measured='unavailable' if estimate is None else f'{100*estimate:+.1f} cm'
            draw.text((9,326),f'{args.scale}x body  |  {side} stance  |  simulation {f/50:.2f} s   |   sampled at 5 Hz',font=font)
            draw.text((9,350),f'Right minus left ankle height: estimate {measured}   reference {100*row["reference_right_minus_left_m"]:+.1f} cm',font=font)
            draw.text((9,375),'Yellow cross: RGB prediction     Cyan ring: reference ankle projection',font=font)
            enc.stdin.write(image.tobytes())
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError('Replay encoding failed')
