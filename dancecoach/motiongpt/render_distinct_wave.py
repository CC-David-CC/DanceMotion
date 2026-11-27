"""Render the retargeted right arm and its MuJoCo replay in the initial facing frame."""
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

root=Path(__file__).resolve().parent
rows=json.loads((root/'standing-set/chest-relative-d675-velocity0.125-distinct-step-support.json').read_text())
panels=[]
events=[]
for row in rows:
    if row['candidate']['skill']!='right-wave':
        continue
    for key in ('baseline','candidate'):
        trial=root/row[key]['trial']
        with np.load(trial.parent/'motion.npz') as archive:
            source=archive['positions_y_up']
        fps=json.loads((trial.parent/'generation.json').read_text())['fps']
        lateral=source[0,2]-source[0,1]
        lateral[1]=0
        lateral/=np.linalg.norm(lateral)
        up=np.array([0.,1.,0.])
        source=source@np.stack((lateral,up,np.cross(lateral,up))).T
        src_time=np.arange(len(source))/fps
        with np.load(trial/'motion.npz') as archive:
            valid=archive['time_s']<=src_time[-1]
            times=archive['time_s'][valid]
            arm=archive['positions_y_up'][valid][:,[17,19,21]]
        arm=arm-arm[:,:1]
        lengths=np.linalg.norm(np.diff(arm,axis=1),axis=2).mean(axis=0)
        source_arm=source[:,[17,19,21]].reshape(len(source),9)
        interpolated=np.stack([np.interp(times,src_time,v) for v in source_arm.T],axis=1).reshape(-1,3,3)
        bones=np.diff(interpolated,axis=1)
        target=np.zeros_like(arm)
        target[:,1:]=np.cumsum(bones/np.linalg.norm(bones,axis=2,keepdims=True)*lengths[None,:,None],axis=1)
        errors=np.linalg.norm(arm[:,2]-target[:,2],axis=1)/lengths.sum()
        np.testing.assert_allclose(errors.mean(),row[key]['mean_wrist_error_arm_lengths'][1],rtol=1e-5)
        peak=int(np.argmax(errors))
        dancer='shorter' if row[key]['build']=='longer thighs' else 'taller'
        setting='baseline' if key=='baseline' else 'one-eighth arm-velocity feedback'
        panel=('top' if dancer=='shorter' else 'bottom')+' '+('left' if key=='baseline' else 'right')
        delta=(arm[peak,2]-target[peak,2])/lengths.sum()
        components=dict(zip(('lateral','vertical','depth'),map(float,delta),strict=True))
        np.testing.assert_allclose(np.linalg.norm(list(components.values())),errors[peak])
        events.append(dict(id=f'wave-483-error-{dancer}-{key}',
            session=f'Wave 483 · {dancer} dancer · worst right wrist tracking error',
            label=f'Wave 483 · {dancer} dancer · {setting} · worst wrist error',
            video='wave-483-tracking.mp4',start_s=peak/50,end_s=(peak+1)/50,
            dancer=dancer,controller=setting,panel=panel,
            mean_right_wrist_error_arm_lengths=round(float(errors.mean()),4),
            max_right_wrist_error_arm_lengths=round(float(errors[peak]),4),
            peak_offset_arm_lengths={axis:round(value,4) for axis,value in components.items()},
            dominant_peak_axis=max(components,key=lambda axis:abs(components[axis])),
            peak_axis_convention='Simulated wrist minus target, after aligning shoulders. Positive vertical means higher. Lateral increases to the dancer’s initial right. Depth is perpendicular to the front projection.',
            movie_time_of_max_s=peak/50,simulation_time_of_max_s=round(float(times[peak]),2),
            evidence='3D shoulder-relative wrist position against the retargeted generated arm. Times on the video clock start with the first integrated pose.'))
        actual_height=arm[:,2,1]/lengths.sum()
        target_height=target[:,2,1]/lengths.sum()
        def rise_frame(height):
            rises=np.flatnonzero(np.diff((height>0).astype(int))==1)+1
            assert len(rises)==1 and height[0]<=0
            return int(rises[0])
        actual_rise=rise_frame(actual_height)
        target_rise=rise_frame(target_height)
        caught=int(np.flatnonzero((target_height>0) & (actual_height>=target_height))[0])
        assert target_rise<actual_rise<=caught and actual_height[caught-1]<target_height[caught-1]
        events.append(dict(id=f'wave-483-height-{dancer}-{key}',
            session=events[-1]['session'],label=f'Wave 483 · {dancer} dancer · {setting} · wrist catches target height',
            video='wave-483-tracking.mp4',start_s=caught/50,end_s=(caught+1)/50,
            dancer=dancer,controller=setting,panel=panel,
            movie_time_first_target_wrist_above_shoulder_s=target_rise/50,
            movie_time_first_simulated_wrist_above_shoulder_s=actual_rise/50,
            sampled_shoulder_crossing_delay_s=(actual_rise-target_rise)/50,
            movie_time_first_caught_target_height_while_target_raised_s=caught/50,
            simulation_time_of_catch_s=round(float(times[caught]),2),
            simulated_height_at_catch_arm_lengths=round(float(actual_height[caught]),4),
            target_height_at_catch_arm_lengths=round(float(target_height[caught]),4),
            remaining_3d_wrist_error_at_catch_arm_lengths=round(float(errors[caught]),4),
            evidence='First 50 Hz movie sample where the simulated wrist reached or exceeded the still-raised target wrist height. Heights use the same shoulder origin; the 3D positions can differ.'))
        panels.append((times,arm/lengths.sum(),target/lengths.sum(),errors))
assert len(panels)==4
times=panels[0][0]
for panel in panels:
    np.testing.assert_array_equal(panel[0],times)

video=root.parent/'site/6/wave-483-tracking.mp4'
font_file='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
title=ImageFont.truetype(font_file,22)
label=ImageFont.truetype(font_file,17)
encoder=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','640x640','-r','50','-i','-','-c:v','libx264','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(video)],stdin=subprocess.PIPE)
for i,t in enumerate(times):
    image=Image.new('RGB',(640,640),'#17212a')
    draw=ImageDraw.Draw(image)
    draw.text((16,8),'Wave 483',font=title)
    draw.text((515,12),f'{i/50:.2f} s',font=title)
    draw.text((16,42),'Target arm',font=label,fill='#ffd16b')
    draw.text((142,42),'Simulated arm',font=label,fill='#77dfdc')
    for j,(_,arm,target,error) in enumerate(panels):
        x=(j%2)*320
        y=74+(j//2)*280
        draw.text((x+12,y),('Baseline','One-eighth feedback')[j%2],font=title)
        draw.text((x+12,y+31),('Shorter, longer thighs','Taller, longer torso')[j//2],font=label)
        for pose,color,width in [(target,'#ffd16b',6),(arm,'#77dfdc',3)]:
            points=[(round(x+150+100*a),round(y+157-100*b)) for a,b,_ in pose[i]]
            draw.line(points,fill=color,width=width)
            u,v=points[-1]
            draw.ellipse((u-width,v-width,u+width,v+width),outline=color,width=2)
        depth=arm[i,2,2]-target[i,2,2]
        draw.text((x+12,y+227),f'Depth offset  {depth:+.2f} arm lengths',font=label)
        draw.text((x+12,y+250),f'3D wrist error  {error[i]:.2f} arm lengths',font=label)
    encoder.stdin.write(image.tobytes())
encoder.stdin.close()
if encoder.wait():
    raise RuntimeError('Wave encoding failed')

catalog_path=video.with_name('events.json')
catalog=json.loads(catalog_path.read_text())
ids={event['id'] for event in events}
catalog['events']=[e for e in catalog['events'] if e['id'] not in ids]+events
catalog_path.write_text(json.dumps(catalog,indent=2)+'\n')
