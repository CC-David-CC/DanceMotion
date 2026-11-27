"""Score frozen image-derived durations and render the two attempts on the same video clock."""
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

base=Path(__file__).resolve().parent
folder=base/'ankle-retry'
answer=json.loads((folder/'answer.json').read_text())
truth=json.loads((base/'prompted-transfer-control/left-dwell-retry/comparison.json').read_text())
predfile=folder/'tracked-recovery-ankle-predictions.json'
assert hashlib.sha256(predfile.read_bytes()).hexdigest()==answer['predictions_sha256']
points={(r['stream'],r['frame']):r['ankles'] for r in json.loads(predfile.read_text())['records']}
site=base.parents[2]/'site/6'
scores=[]
for run in answer['attempts']:
    key=run['attempt']
    trajectory=base.parents[1]/truth[key]['trial']/'motion.npz'
    with np.load(trajectory) as motion:
        pos=motion['positions_y_up'][::10]
        heights=pos[:,8,1]-pos[:,7,1]
    samples=run['samples']
    assert len(samples)==len(heights)
    # Same sample times and same height threshold for the geometry comparison.
    active=np.r_[False,heights>.03,False]
    edges=np.flatnonzero(active[1:]!=active[:-1]).reshape(-1,2)
    height_duration=max(((stop-start-1)/5 for start,stop in edges),default=0.)
    physical=truth[key]['stance']['left']['upright_within_15deg']['duration_s']
    scores.append(dict(attempt=key,samples=len(samples),available=run['available'],rgb_s=run['duration_s'],
                       sampled_reference_ankle_height_s=height_duration,physical_hold_s=physical,
                       observed_video_interval_s=run['longest_video_interval_s']))
result=dict(frozen_answer_sha256=hashlib.sha256((folder/'answer.json').read_bytes()).hexdigest(),
            attempts=scores,estimated_change_s=answer['observed_change_s'])
(folder/'evaluation.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result),flush=True)
video='ankle-duration-rgb-comparison.mp4'
encoder=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s','640x404','-r','5',
                          '-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(site/video)],stdin=subprocess.PIPE)
for i in range(max(s['samples'] for s in scores)):
    canvas=np.zeros((404,640,3),np.uint8)
    for j,(run,slot,stream) in enumerate(zip(answer['attempts'],('left','right'),'AC')):
        x=320*j
        if i>=len(run['samples']):
            continue
        row=run['samples'][i]
        frame=row['frame']
        img=cv2.imread(str(folder/slot/'front'/f'frame-{frame:04d}.png'))
        for ankle,point in enumerate(points[(stream,frame)]):
            if point is not None:
                cv2.drawMarker(img,tuple(point),[(255,240,80),(40,220,255)][ankle],cv2.MARKER_CROSS,10,1)
        canvas[:320,x:x+320]=img
        height=row['height_m']
        reading='unavailable' if height is None else f'{100*height:+.1f} cm'
        for y,line in [(340,run['attempt'].capitalize()+f'  {(frame-1)/50:.1f} s'),(363,'Right minus left ankle: '+reading),
                       (386,'Above 3 cm' if height is not None and height>.03 else 'No measured lift above 3 cm')]:
            cv2.putText(canvas,line,(x+7,y),cv2.FONT_HERSHEY_SIMPLEX,.50,(220,235,235),1,cv2.LINE_AA)
    encoder.stdin.write(canvas.tobytes())
encoder.stdin.close()
if encoder.wait(): raise RuntimeError('Encoding failed')
events=[]
for row in scores:
    a,b=row['observed_video_interval_s']
    events.append(dict(id='camera-duration-'+row['attempt'],session='Two-camera RGB duration comparison of the original and retried left stance',subject='One simulated dancer on left foot',label=row['attempt'].capitalize()+' visible right ankle lift',
                       attempt=row['attempt'],video=video,start_s=a,end_s=b,duration_s=row['rgb_s'],producer='Frozen ankle templates and optical flow, stereo reconstruction with supplied calibration',
                       measurement=answer['method'],observation_available=row['available'],total=row['samples'],
                       scope='The visible height interval alone cannot establish physically supported balance or contact.'))
events[1]['change_from_original_s']=result['estimated_change_s']
p=site/'events.json';catalog=json.loads(p.read_text())
catalog['events']=[e for e in catalog['events'] if e['id'] not in {n['id'] for n in events}]+events
p.write_text(json.dumps(catalog,indent=2)+'\n')
p=site/'index.html';s=p.read_text()
begin='<!-- ankle duration from images -->';end='<!-- end ankle duration from images -->'
if begin in s: s=s[:s.index(begin)]+s[s.index(end)+len(end):]
mark='<!-- end duration retry -->'
assert s.count(mark)==1
p.write_text(s.replace(mark,mark+begin+f'<p>What could the cameras measure? The right ankle stayed more than 3 cm above the left for {scores[0]["rgb_s"]:.1f} s in the original and {scores[1]["rgb_s"]:.1f} s in the retry. <a href="{video}#t={events[0]["start_s"]}">Compare the RGB measurements side by side</a>. The two calibrated views provide ankle heights. The simulation separately measures sole clearance and floor contact.</p>'+end))
