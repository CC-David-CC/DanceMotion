"""Compare decoded targets with their free-root weight-transfer baseline, in front view."""
import json
from pathlib import Path
import argparse
import subprocess
import numpy as np
from PIL import Image,ImageDraw,ImageFont

here=Path(__file__).resolve().parent
lab=here.parents[1]
parser = argparse.ArgumentParser(description=__doc__)
mode = parser.add_mutually_exclusive_group()
mode.add_argument('--authored', action='store_true')
mode.add_argument('--load-gated', action='store_true')
mode.add_argument('--level', action='store_true')
mode.add_argument('--pressure-pitch', action='store_true')
args = parser.parse_args()
runs=json.loads((here/'scores.json').read_text())['prompted_controller_controls']
output=lab.parent/'site/6/one-leg-baseline.mp4'
target_label = 'MotionGPT target · 20 Hz'
if args.authored:
    scored = json.loads((here/'authored-fixed-origin.json').read_text())
    runs = [dict(trial=r['physics']['trial'], requested_stance=r['screen']['stance'])
            for r in scored if r['scale'] == 1.]
    output = lab.parent/'site/6/authored-balance.mp4'
    target_label = 'Authored target · 20 Hz'
if args.load_gated or args.level or args.pressure_pitch:
    filename = 'level-flat-hips-brake-center-gated-results.json' if args.level else 'load-gated-results.json'
    if args.pressure_pitch:
        filename = 'swing-pitch-pressure-level-flat-hips-brake-center-gated-results.json'
    scored = json.loads((here/filename).read_text())
    runs = [dict(trial=r['physics']['trial'], requested_stance=r['stance'], gate=r['gate'])
            for r in scored if r['scale'] == 1.]
    output = lab.parent/'site/6'/('roll-ankle-lift.mp4' if args.level else 'load-gated-lift.mp4')
    if args.pressure_pitch:
        output = lab.parent/'site/6/stance-pressure-lift.mp4'
    target_label = 'Authored legs · command time'
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
chains=((10,7,4,1,0,2,5,8,11),(0,3,6,9,12,15),(9,16,18,20),(9,17,19,21))
with subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','720x384','-r','50',
                       '-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(output)],stdin=subprocess.PIPE) as enc:
    for run in runs:
        trial=lab/run['trial']
        with np.load(trial/'motion.npz') as data:
            times,actual,loads=(data[k] for k in ('time_s','positions_y_up','ground_normal_N_left_right_other'))
        with np.load(trial.parent/'motion.npz') as data: target=data['positions_y_up']
        hz=20 if args.authored or args.load_gated or args.level or args.pressure_pitch else json.loads((trial.parent/'generation.json').read_text())['fps']
        for i,t in enumerate(times):
            if not args.pressure_pitch and t>(len(target)-1)/hz:break
            image=Image.new('RGB',(720,384),'#10191f')
            draw=ImageDraw.Draw(image)
            draw.text((8,8),f"Balance on {run['requested_stance']} foot   {t:.2f} s",font=font)
            target_time = t
            if args.load_gated or args.level or args.pressure_pitch:
                gate = run['gate']
                started = gate['opened_s']
                onset = gate['target_onset_s']
                waiting = started is None or t < started
                target_time = min(t,onset) if waiting else onset+t-started
                draw.text((385,8),'Waiting for shoe load' if waiting else 'Lift enabled',font=font)
            for panel,(pose,x0,title) in enumerate([(target[min(int(target_time*hz), len(target)-1)],target[0,0,0],target_label),
                                                    (actual[i],actual[0,0,0],'MuJoCo controller · 50 Hz')]):
                points=np.column_stack((180+panel*360+(pose[:,0]-x0)*135,332-pose[:,1]*135)).round().astype(int)
                for chain in chains:
                    draw.line([tuple(points[j]) for j in chain],fill='#8dd9d2',width=4)
                draw.text((panel*360+8,40),title,font=font)
            left,right,other=loads[i]
            draw.text((12,350),f'Floor load     left sole {left:.0f} N      right sole {right:.0f} N      other body parts {other:.0f} N',font=font)
            enc.stdin.write(image.tobytes())
    enc.stdin.close()
    assert enc.wait()==0
