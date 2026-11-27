"""Render the reference performance from DanceMotion's canonical joint positions."""
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[2] / 'src'))
from kinematics import make_dancer
from foot_states import generate_foot_state
from make_releve_sequence import smoothstep5, motion_weight

rig = make_dancer()
fps = 24
frames = []
video = OUT / 'performance.mp4'
command = ['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
           '-s','640x480','-r',str(fps),'-i','-','-c:v','libx264','-pix_fmt','yuv420p',
           '-movflags','+faststart',str(video)]
with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
    for i in range(192):
        yaw = 2 * math.pi * smoothstep5(min(i / 47, 1))
        ankle = 22 * motion_weight(i, 48) + 35 * motion_weight(i, 120)
        state = generate_foot_state(rig, -ankle, ankle)
        points = {}
        for name, (x,y,z) in state['positions'].items():
            points[name] = (x*math.cos(yaw)-y*math.sin(yaw), x*math.sin(yaw)+y*math.cos(yaw), z)
        def project(point):
            x,y,z = point
            return (round(640+450*x),round(845-450*z+60*y))
        im = Image.new('RGB',(1280,960),'#182634')
        draw = ImageDraw.Draw(im)
        draw.rectangle((0,845,1280,960),fill='#304452')
        bones = sorted((j for j in rig.joints.values() if j.parent),key=lambda j: points[j.name][1])
        for j in bones:
            a,b = project(points[j.parent]),project(points[j.name])
            color = '#67cec4' if j.name.startswith('left') else '#eda87b' if j.name.startswith('right') else '#e8d9bc'
            w = 12 if 'toe' in j.name or 'foot' in j.name else 18
            draw.line([a,b], fill=color,width=w)
            draw.ellipse((b[0]-w//2,b[1]-w//2,b[0]+w//2,b[1]+w//2),fill=color)
        encoder.stdin.write(im.resize((640,480),Image.Resampling.LANCZOS).tobytes())
        frames.append(dict(t=i/fps,yaw_rad=yaw,ankle_flexion_deg=-ankle,world_m=points))
    encoder.stdin.close()
    if encoder.wait(): raise RuntimeError('Video encoding failed')
assert frames[47]['yaw_rad']==2*math.pi
events=[]
for idx,(start,end,label) in enumerate([(0,48,'full turn'),(48,105,'first rise and lower'),(120,177,'second rise and lower')]):
    event=dict(id=f'e{idx+1}',label=label,start_s=start/fps,end_s=end/fps,track='dancer_001')
    if idx:
        neutral=frames[start]['world_m']['left_hindfoot'][2]
        event['peak_left_hindfoot_rise_cm']=100*(max(f['world_m']['left_hindfoot'][2] for f in frames[start:end])-neutral)
    events.append(event)
assert events[2]['peak_left_hindfoot_rise_cm']>events[1]['peak_left_hindfoot_rise_cm']>0
assert all(f['ankle_flexion_deg']==0 for f in frames[105:120])
events.insert(2,dict(id='rest',label='flat-footed pause',start_s=105/fps,end_s=120/fps,track='dancer_001'))
probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_streams','-of','json',video]))['streams'][0]
assert int(probe['nb_read_frames'])==len(frames) and float(probe['duration'])==8
(OUT/'frames.json').write_text(json.dumps(frames))
record=dict(session='phrase-v1',producer='build.py',source='authored reference kinematics',view='front',fps=fps,
            duration_s=8,events=events,media_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),
            frames_sha256=hashlib.sha256((OUT/'frames.json').read_bytes()).hexdigest())
(OUT/'reference.json').write_text(json.dumps(record,indent=2)+'\n')
