"""Build the reviewed wrist replay and evidence intervals for the laboratory coach."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from body_size import baseline_equivalent_pose
from run_standing_suite import wave_crossings

site = here.parents[2]/'site/6'
folder = here/'arm-heatmap-transfer/mesh-black'
trial, = (here/'composed-half-speed').glob('*body1.1*')
with np.load(folder/'background-weights/varied-3d.npz') as a:
    xyz = a['wrist_xyz']
with np.load(trial/'motion.npz') as a:
    report = json.loads((trial/'report.json').read_text())
    pose = baseline_equivalent_pose(a['positions_y_up'],report['body_scale'],report['arm_ratio'])
    truth = a['positions_y_up'][:,20:22,:][:,:,[0,2,1]].copy()
    truth[:,:,1] *= -1
cal = json.loads((trial/'blender-views/calibration-and-joints.json').read_text())
assert len(xyz)==len(truth)==len(cal['time_s'])
errors = 100*np.linalg.norm(xyz-truth,axis=2)
accepted = np.isfinite(errors)
good = errors<=10
session = 'Planted wave on black — wrist measurement intervals'
movie = 'planted-wave-wrist-intervals.mp4'
base = dict(session=session,subject='longer-torso simulated dancer',video=movie,
            producer='Frozen varied-background arm models with 4 px stereo agreement; MuJoCo reference for evaluation',
            uncertainty='Synthetic audit. Errors require simulator reference. Missing samples carry no inferred position.')
events = []
for i,side in enumerate(('left','right')):
    record = dict(base,id=f'planted-black-{side}-coverage',label=f'{side.title()} wrist coverage and accuracy',
                  start_s=0,end_s=round(len(truth)/50,2),measured=int(accepted[:,i].sum()),total=len(truth),
                  within_10cm=int(good[:,i].sum()))
    events.append(record)
    for state,mask in [('within 10 cm',good[:,i]),('over 10 cm',accepted[:,i]&~good[:,i]),('unavailable',~accepted[:,i])]:
        indices = np.flatnonzero(mask)
        if not len(indices):
            continue
        runs = np.split(indices,np.flatnonzero(np.diff(indices)>1)+1)
        run = max(runs,key=len)
        events.append(dict(base,id=f'planted-black-{side}-{state.replace(" ","-")}',label=f'Longest continuous {side} wrist interval {state}',
                           start_s=float(run[0]/50),end_s=float((run[-1]+1)/50),samples=len(run),
                           status=state,side=side, interval_convention='Video time from first sample, exclusive end'))
# Counted windows finish at the return threshold. They exclude the trailing arm lowering.
lateral = pose[0,2]-pose[0,1]
lateral[1] = 0
lateral /= np.linalg.norm(lateral)
path = (pose[:,21]-pose[:,17]) @ lateral
runs = [(start,crossings) for start,crossings in wave_crossings(path,pose[:,21,1]>pose[:,19,1]) if crossings]
assert len(runs)==1 and len(runs[0][1])==4
start,crossings = runs[0]
for number in (1,2):
    ticks = crossings[2*(number-1):2*number]
    end = ticks[-1]+1
    events.append(dict(base,id=f'planted-black-repetition-{number}',label=f'Counted wave {number} right-wrist observation coverage',
                       repetition=number,start_s=start/50,end_s=end/50,total=end-start,
                       measured=int(accepted[start:end,1].sum()),within_10cm=int(good[start:end,1].sum()),
                       reference_crossings_s=[t/50 for t in ticks],
                       observed_at_crossings=[bool(accepted[t,1]) for t in ticks],
                       boundary_method='MuJoCo reference with size-normalized shoulder-relative lateral travel. First window starts when wrist rises above elbow. Each window ends after its second 8 cm alternating threshold crossing.',
                       interpretation='Coverage of a reference-defined interval. Wave counts and timings have not been recovered independently from RGB.'))
    start = end
audit = json.loads((site/'planted-wave-rgb-counts.json').read_text())
black = audit['conditions']['mesh-black-varied']
events.append(dict(base,id='planted-black-independent-wave-count',label='Can camera observations independently count the two waves on black?',
                   start_s=0,end_s=len(truth)/50,method=audit['method'],
                   reference_waves=len(audit['full_reference']['repetitions']),
                   complete_observed_repetitions=len(black['rgb']['repetitions']),
                   complete_repetitions_with_perfect_positions_at_observed_samples=len(black['reference_at_observed_samples']['repetitions']),
                   usable_arm_frames=black['rgb']['valid_frames'],total=len(truth),
                   missing_frame_control='Replacing the estimated joints by exact simulator positions only where observations existed still recovered zero complete waves. The same counter found two waves with the full simulator trajectory.',
                   conclusion='Independent camera count unresolved because the observation gaps interrupt the excursions. Zero complete observed repetitions allows no claim that the dancer performed zero waves.'))
font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15)
encoder = subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s','640x388','-r','50',
                            '-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(site/movie)],stdin=subprocess.PIPE)
for t in range(len(truth)):
    frame = Image.new('RGB',(640,388),'#162029')
    draw = ImageDraw.Draw(frame)
    for k,(view,c) in enumerate(cal['views'].items()):
        with Image.open(folder/view/f'frame-{t+1:04}.png') as image:
            frame.paste(image.convert('RGB'),(k*320,0))
        camera = np.array(c['projection']) @ np.array(c['world_to_camera'])
        for side in range(2):
            x,y = np.array(c['pixels'][t][20+side])+[320*k,0]
            draw.ellipse((x-4,y-4,x+4,y+4),outline='cyan',width=2)
            if accepted[t,side]:
                clip = camera @ np.r_[xyz[t,side],1.]
                x,y = (clip[:2]/clip[3]*[.5,-.5]+.5)*320+[320*k,0]
                draw.line((x-5,y,x+5,y),fill='yellow',width=2)
                draw.line((x,y-5,x,y+5),fill='yellow',width=2)
        draw.text((k*320+8,4),view,font=font)
    for i,s in enumerate(('Left','Right')):
        label = f'{errors[t,i]:.1f} cm error' if accepted[t,i] else 'no measurement'
        draw.text((8+320*i,324),f'{s} wrist   {label}',font=font)
    draw.text((8,353),f'{t/50:.2f} s     Cyan ring  reference      Yellow cross  estimate',font=font)
    encoder.stdin.write(frame.tobytes())
encoder.stdin.close()
assert encoder.wait()==0
catalog = site/'events.json'
data = json.loads(catalog.read_text())
data['events'] = [e for e in data['events'] if e['session']!=session]+events
catalog.write_text(json.dumps(data,indent=2)+'\n')
print([(e['label'],e['start_s'],e['end_s']) for e in events])
