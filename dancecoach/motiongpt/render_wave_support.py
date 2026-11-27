"""Replay the failed and recovered bank wave with side-view contact measurements."""
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image,ImageDraw,ImageFont

root=Path(__file__).resolve().parent
site=root.parent/'site/6'
bank=root/'standing-set/frozen-bank-01/right-wave-261125714'
base=next(bank.glob('*d675-arm-gravity*thigh1.1*-reach-aware-ankles'))
paths=[base,base.with_name(base.name+'-quadratic-lean')]
runs=[]
for path in paths:
    samples=json.loads((path/'support.json').read_text())
    with np.load(path/'motion.npz') as motion:
        pose=motion['positions_y_up']
        # MuJoCo world forward is -z in the y-up recording.
        side=np.stack([-pose[:,:,2],pose[:,:,1]],axis=-1)
        times=motion['time_s']
        np.testing.assert_allclose(times,[s['time_s'] for s in samples])
        runs.append((side,samples,motion['ground_normal_N_left_right_other'],times))
np.testing.assert_array_equal(runs[0][3],runs[1][3])
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15)
video=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','840x380','-r','50',
                        '-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(site/'wave-support-lean.mp4')],stdin=subprocess.PIPE)
for i,time_s in enumerate(times):
    image=Image.new('RGB',(840,380),'#10191f')
    draw=ImageDraw.Draw(image)
    for col,(pose,samples,loads,_) in enumerate(runs):
        start=420*col
        def x(y): return start+65+y*180
        floor=328
        xy=[(x(y),floor-z*180) for y,z in pose[i]]
        for chain in ((10,7,4,1,0,2,5,8,11),(0,3,6,9,12,15),(9,16,18,20),(9,17,19,21)):
            draw.line([xy[k] for k in chain],fill='#ffba7a' if chain[-1]==21 else '#98d8d0',width=3)
        s=samples[i]
        draw.line((start,floor,start+419,floor),fill='#778185')
        if s['front_loaded_contact_y_m'] is not None:
            a,b=x(s['rear_loaded_contact_y_m']),x(s['front_loaded_contact_y_m'])
            draw.rectangle((a-1,floor-2,b+1,floor+2),fill='#71e798')
        center=x(s['com_y_m'])
        draw.ellipse((center-4,floor-10,center+4,floor-2),fill='white')
        draw.text((start+8,7),('Original controller','Pressure-guided lumbar lean')[col],font=font)
        draw.text((start+8,30),f'{time_s:.2f} s    Sole load {sum(loads[i,:2]):.0f} N',font=font)
        draw.text((start+8,350),'White: projected COM   Green: loaded contacts',font=font)
    video.stdin.write(image.tobytes())
video.stdin.close()
assert video.wait()==0
index=next(i for i,load in enumerate(runs[0][2]) if sum(load[:2])<=0 or load[2]>0)
session='Longer-thigh bank wave with pressure-guided lumbar lean'
s=runs[0][1][150]
event=dict(id='pressure-lean-transfer-wave',session=session,label='Forward balance and wave recovery',
           video='wave-support-lean.mp4',start_s=2.0,end_s=4.2,
           original_simulation_time_s=s['time_s'],original_com_ahead_of_front_loaded_contact_cm=round((s['com_y_m']-s['front_loaded_contact_y_m'])*100,1),
           original_first_unsupported_sample_s=round(float(times[index]),2),
           comparison='Both controllers use damping 675. Revised lumbar pitch uses foot pressure and pelvis speed during loaded stance, with the gain tapered according to the source motion’s bilateral arm excursion.',
           original_sole_supported_samples=sum(bool(sum(l[:2])>0 and l[2]==0) for l in runs[0][2]),revised_sole_supported_samples=sum(bool(sum(l[:2])>0 and l[2]==0) for l in runs[1][2]),
           frames=len(times),motion='Two simulated cycles; right wrist above elbow for counted excursions.')
for label,group in [('development',''),('previously_failed_bank','-transfer'),('additional_distinct_targets','-distinct')]:
    report=json.loads((site/('proportioned-basics-d675'+group+'-quadratic-lean.json')).read_text())
    rows=report['trials']
    event[label]=dict(passed=sum(t['passed'] for t in rows),trials=len(rows))
    if group=='-transfer':
        wave=next(t for t in rows if t['skill']=='right-wave' and t['build']=='longer thighs')
        event['recovered_wave_mean_right_wrist_error_arm_lengths']=round(wave['mean_wrist_error_arm_lengths'][1],3)
catalog=json.loads((site/'events.json').read_text())
catalog['events']=[e for e in catalog['events'] if e['id']!=event['id']]+[event]
(site/'events.json').write_text(json.dumps(catalog,indent=2)+'\n')
