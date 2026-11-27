"""Match first-frame foreground height to the training median by zooming about image center."""
import json
import sys
import hashlib
from pathlib import Path

import cv2
import numpy as np

here=Path(__file__).resolve().parent
training=here.parents[2]/'evidence/page10/gap-wrist/angle/orbit/wrist-heatmap/background/training.npz'
source=here/'arm-heatmap-transfer/bank714-gray'
padded = '--padded' in sys.argv
detector = padded or '--detector' in sys.argv
box_source = source.with_name('bank714-detector')
out=source.with_name('bank714-padded' if padded else 'bank714-detector' if detector else 'bank714-scaled')
out.mkdir(exist_ok=True)

def height(image):
    foreground=np.abs(image.astype(int)-int(image[0,0]))>12
    return int(np.ptp(np.where(foreground)[0])+1)

with np.load(training) as a:
    target=float(np.median([height(frame) for frame in a['x']]))*2
report={}
boxes={}
if detector:
    for row in json.loads((box_source/'detections.json').read_text())['rows']:
        view=row['view']
        image=box_source/'inputs/bank714/gray'/view/f"frame-{1+row['tick']:04d}.jpg"
        assert hashlib.sha256(image.read_bytes()).hexdigest()==row['sha256']
        if len(row['native'])==1 and view not in boxes:
            boxes[view]=dict(row['native'][0],tick=row['tick'])
for view in ('front','oblique'):
    files=sorted((source/view).glob('frame-*.png'))
    first=cv2.imread(str(files[0]),cv2.IMREAD_GRAYSCALE)
    initial_height=boxes[view]["box"][3]-boxes[view]["box"][1] if detector else height(first)
    height_multiplier = 1.25 if padded else 1.0
    scale=target/(initial_height*height_multiplier)
    affine=cv2.getRotationMatrix2D((159.5,159.5),0,scale)
    panels=[]
    clipped=0
    for f in files:
        im=cv2.imread(str(f),cv2.IMREAD_GRAYSCALE)
        zoom=cv2.warpAffine(im,affine,(320,320),flags=cv2.INTER_LINEAR,borderValue=int(im[0,0]))
        clipped+=int(np.any(np.abs(np.concatenate([zoom[0],zoom[-1],zoom[:,0],zoom[:,-1]]).astype(int)-int(im[0,0]))>12))
        panels.append(cv2.resize(zoom,(160,160),interpolation=cv2.INTER_AREA))
    np.savez_compressed(out/f'rgb-wave-{view}.npz',images=np.stack(panels))
    report[view]=dict(scale=scale,center_px=159.5,initial_height_px=initial_height,target_height_px=target,
                      box_height_multiplier=height_multiplier,edge_foreground_frames=clipped)
    if detector:
        report[view].update(acquired_tick=boxes[view]['tick'],person_score=boxes[view]['person_score'],box_xyxy=boxes[view]['box'])
(out/'zoom.json').write_text(json.dumps(report,indent=2)+'\n')
print(report)
