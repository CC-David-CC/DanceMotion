"""Score frozen RGB wrist detections and triangulate simultaneous confident pairs."""
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw

here = Path(__file__).resolve().parent
output = here/'composed-half-speed'
site = here.parents[2]/'site/6'
folder, = output.glob('*body1.1*')
views = folder/'blender-views'
native = output/'vitpose-native.json'
data = json.loads(native.read_text())
assert data['manifest_sha256'] == hashlib.sha256((output/'vitpose-inputs.json').read_bytes()).hexdigest()
cal = json.loads((views/'calibration-and-joints.json').read_text())
rows = data['rows']
ticks = len(cal['time_s'])
report = dict(confidence_threshold=.2, predictions_sha256=hashlib.sha256(native.read_bytes()).hexdigest(),
              model_hashes=data['model_hashes'], frames=ticks, views={})
systems, masks, overlay = [], [], {}
for name, view in cal['views'].items():
    stream = [r for r in rows if r['view']==name]
    assert [r['tick'] for r in stream]==list(range(ticks))
    pred = np.array([r['poses'][0]['points'][10] for r in stream])
    conf = np.array([r['poses'][0]['scores'][10] for r in stream])
    mask = conf >= .2
    labels = np.asarray(view['pixels'])
    err = np.linalg.norm(pred-labels[:,21],axis=1)
    opposite = np.linalg.norm(pred-labels[:,20],axis=1)
    report['views'][name] = dict(confident=int(mask.sum()), median_error_px=float(np.median(err[mask])) if mask.any() else None,
                                 within_5px=int(((err<=5)&mask).sum()), closer_to_left=int(((opposite<err)&mask).sum()))
    overlay[name] = (pred,mask,labels[:,21])
    clip = np.asarray(view['projection']) @ np.asarray(view['world_to_camera'])
    ndc = (pred/320-.5)*[2,-2]
    systems.extend([ndc[:,i,None]*clip[3]-clip[i] for i in range(2)])
    masks.append(mask)
mask = np.logical_and.reduce(masks)
xyz = np.linalg.svd(np.stack(systems,axis=1))[2][:,-1]
xyz = xyz[:,:3]/xyz[:,3:4]
with np.load(folder/'motion.npz') as a:
    true = a['positions_y_up'][:,21,[0,2,1]].copy()
true[:,1] *= -1
err = np.linalg.norm(xyz-true,axis=1)*100
report['stereo'] = dict(pairs=int(mask.sum()),within_10cm=int(((err<=10)&mask).sum()),
                        median_error_cm=float(np.median(err[mask])) if mask.any() else None,
                        p95_error_cm=float(np.percentile(err[mask],95)) if mask.any() else None)
# Test an image-only geometric consistency filter on the already frozen detections.
consistent = mask.copy()
for name, view in cal['views'].items():
    clip = np.asarray(view['projection']) @ np.asarray(view['world_to_camera'])
    projected = np.column_stack([xyz, np.ones(ticks)]) @ clip.T
    uv = (projected[:, :2]/projected[:, 3:4]*[.5,-.5]+.5)*320
    consistent &= (projected[:,3]>0) & (np.linalg.norm(uv-overlay[name][0],axis=1)<=3)
report['stereo_reprojection_3px'] = dict(pairs=int(consistent.sum()), within_10cm=int(((err<=10)&consistent).sum()),
                                          median_error_cm=float(np.median(err[consistent])) if consistent.any() else None)
(site/'composed-wave-vitpose.json').write_text(json.dumps(report,indent=2)+'\n')
encoder = subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','640x350','-r','50',
                            '-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(site/'composed-wave-vitpose.mp4')],stdin=subprocess.PIPE)
for i in range(ticks):
    frame = Image.new('RGB',(640,350),'#151820')
    draw = ImageDraw.Draw(frame)
    for n,(name,(pred,valid,truth)) in enumerate(overlay.items()):
        with Image.open(views/name/f'rgb-{i+1:04}.png') as im:
            frame.paste(im.convert('RGB'),(320*n,0))
        x,y = truth[i]+[320*n,0]
        draw.ellipse((x-5,y-5,x+5,y+5),outline='cyan',width=2)
        if valid[i]:
            x,y = pred[i]+[320*n,0]
            draw.line((x-5,y,x+5,y),fill='yellow',width=2)
            draw.line((x,y-5,x,y+5),fill='yellow',width=2)
        draw.text((320*n+6,326),name+'   cyan: true wrist   yellow: ViTPose',fill='white')
    encoder.stdin.write(frame.tobytes())
encoder.stdin.close()
assert encoder.wait()==0
print(json.dumps(report['views']),report['stereo'])
