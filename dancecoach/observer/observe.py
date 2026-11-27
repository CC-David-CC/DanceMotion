"""Extract image-plane motion of a single two-color skeleton, without calibration."""
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

# Allow only declared inputs and the interpreter/runtime mount points.
allowed = {'usr','lib','lib64','etc','dev','proc','tmp','observe.py','input.mp4'}
unexpected = {p.name for p in Path('/').iterdir()} - allowed
if unexpected or any(Path(p).exists() for p in ('/home','/reference.json','/frames.json')):
    raise RuntimeError('Observer filesystem isolation failed')
clip = Path('/input.mp4')
probe = json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_streams','-of','json',clip]))['streams'][0]
width,height = probe['width'],probe['height']
num,den = map(int,probe['avg_frame_rate'].split('/'))
fps = num/den
raw = subprocess.check_output(['ffmpeg','-loglevel','error','-i',clip,'-f','rawvideo','-pix_fmt','rgb24','-'])
frames = np.frombuffer(raw,dtype=np.uint8).reshape(-1,height,width,3)
samples = []
for frame in frames:
    r,g,b = frame.astype(np.int16).transpose(2,0,1)
    teal = (g-r>40)&(g>130)
    orange = (r-g>35)&(r>150)
    body = (r>150)&(g>140)&(b>100)
    samples.append((int(np.where(body)[0].min()),float(np.median(np.where(teal)[1])-np.median(np.where(orange)[1]))))
top,separation = np.array(samples).T
rise = top[0]-top
def runs(mask):
    edges=np.diff(np.r_[0,mask,0].astype(int))
    return [(int(a),int(b)) for a,b in zip(np.where(edges==1)[0],np.where(edges==-1)[0]) if b-a>=3]
events=[]
for start,end in runs(rise>=2):
    events.append(dict(label='rise and lower', start_s=start/fps,end_s=end/fps,peak_top_edge_rise_px=float(max(rise[start:end]))))
swapped = runs(separation*separation[0]<0)
if swapped:
    events.append(dict(label='colored sides exchange image positions',start_s=swapped[0][0]/fps,end_s=swapped[-1][1]/fps))
events.sort(key=lambda e:e['start_s'])
for i,event in enumerate(events): event['id']=f'obs{i+1}'
print(json.dumps(dict(input_sha256=hashlib.sha256(clip.read_bytes()).hexdigest(),calibration=None,
    frames=len(frames),fps=fps,method='colored limb centroids and vertical silhouette displacement',
    limitations='Single stylized figure. Top-edge displacement in pixels. No metric heel height, full-turn angle or identity inference.',
    events=events),indent=2))
