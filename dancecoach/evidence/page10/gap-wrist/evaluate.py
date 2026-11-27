"""Match webcam frames to source renders only after persisting observer output."""
import base64
import hashlib
import io
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

here=Path(__file__).resolve().parent
root=here.parents[2]
fixture=root/'site/10/camera-gap/retry.json'
data=json.loads(fixture.read_bytes())
prediction_path=here/'predictions.json'
predictions=json.loads(prediction_path.read_bytes())
assert predictions['fixture_sha256']==hashlib.sha256(fixture.read_bytes()).hexdigest()
video=root/'site/10/raise-right-two-views.mp4'
assert hashlib.sha256(video.read_bytes()).hexdigest()==data['source_sha256']
raw=subprocess.check_output(['ffmpeg','-v','error','-i',str(video),'-vf','crop=320:320:0:320',
                             '-f','rawvideo','-pix_fmt','rgb24','-'])
reference=np.frombuffer(raw,np.uint8).reshape(-1,320,320,3).astype(np.float32)
calibration,=(root/'motiongpt/standing-set/raise-right').glob('*body0.9*-scaled-gains/blender-views/calibration-and-joints.json')
targets=np.asarray(json.loads(calibration.read_text())['views']['oblique']['pixels'])[::10,[17,19,21]]
assert len(targets)==len(reference)
def height(points):
    return float((points[0,1]-points[2,1])/np.linalg.norm(np.diff(points,axis=0),axis=1).sum())

records={(r['frame'],r['variant']):r for r in predictions['records']}
def joints(row):
    pose=row['pose']
    if pose['detected_up_to_two']!=1:return None
    names=['right_shoulder','right_elbow','right_wrist']
    if any(n not in pose['points'] for n in names):return None
    points=np.array([pose['points'][n] for n in names])*pose['size']+row['crop_origin']
    if min(np.linalg.norm(np.diff(points,axis=0),axis=1))<2:return None
    return points*320/np.array(row['source_size'])

rows=[]
for frame in data['gap']['frames']:
    seq=frame['frame']
    im=Image.open(io.BytesIO(base64.b64decode(data['images'][frame['image']].split(',')[1])))
    errors=np.abs(reference-np.asarray(im.convert('RGB').resize((320,320)),np.float32)).mean(axis=(1,2,3))
    index=int(errors.argmin())
    near=np.flatnonzero(errors<=errors[index]+.25)
    possible=[height(targets[i]) for i in near]
    estimates={}
    for variant in ['original','center_80_percent','fallback']:
        source=variant
        if variant=='fallback':
            source='original' if joints(records[seq,'original']) is not None else 'center_80_percent'
        points=joints(records[seq,source])
        if points is not None:
            estimates[variant]=dict(projected_height=height(points),points=points.tolist(),
                                    wrist_error_px=float(np.linalg.norm(points[2]-targets[index,2])))
    rows.append(dict(frame=seq,nearest_source=index,rgb_mae=float(errors[index]),near_indices=near.tolist(),
                     nearest_points=targets[index].tolist(),nearest_height=height(targets[index]),height_range=[min(possible),max(possible)],estimates=estimates))
summary={}
for name in ['original','center_80_percent','fallback']:
    measured=[r for r in rows if name in r['estimates']]
    errors=[abs(r['estimates'][name]['projected_height']-r['nearest_height']) for r in measured]
    above=[r for r in rows if r['height_range'][0]>0]
    summary[name]=dict(measured=len(measured),total=len(rows),mean_abs_error=float(np.mean(errors)) if errors else None,
                       worst_abs_error=max(errors,default=None),above_in_all_near_renders=len(above),
                       above_correct=sum(name in r['estimates'] and r['estimates'][name]['projected_height']>0 for r in above))
report=dict(fixture_sha256=predictions['fixture_sha256'],predictions_sha256=hashlib.sha256(prediction_path.read_bytes()).hexdigest(),calibration_sha256=hashlib.sha256(calibration.read_bytes()).hexdigest(),summary=summary,frames=rows)
(here/'scores.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(summary,indent=2))

(root/'site/10/camera-gap/wrist.json').write_text(json.dumps(report,separators=(',',':'))+'\n')
