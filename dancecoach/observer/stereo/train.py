"""Fit ridge regression to original arm raises, using both cameras jointly."""
import hashlib
import json
from pathlib import Path
import numpy as np
from estimate import features

folder = Path(__file__).resolve().parent
root = folder.parents[1]
x, y, sources = [], [], []
for side in ('left','right'):
    skill = 'raise-' + side
    video = root/'site/6'/f'{skill}-synchronized.mp4'
    calibration = root/'motiongpt/standing-set'/skill/'standing-controller/blender-views/calibration-and-joints.json'
    views = json.loads(calibration.read_text())['views']
    labels = np.stack([np.array(views[v]['pixels'])[:,[16,17,20,21]] for v in ('front','oblique')], axis=1)
    x.append(features(video))
    y.append(labels.reshape(len(labels), -1))
    sources.append({'video': video.name, 'video_sha256': hashlib.sha256(video.read_bytes()).hexdigest(),
                    'labels_sha256': hashlib.sha256(calibration.read_bytes()).hexdigest()})
x = np.concatenate(x)
y = np.concatenate(y)
mean, intercept = x.mean(0), y.mean(0)
x -= mean
ridge = 0.01
coef = x.T @ np.linalg.solve(x @ x.T + ridge*np.eye(len(x)), y-intercept)
np.savez_compressed(folder/'weights.npz', coef=coef, mean=mean, intercept=intercept)
(folder/'training.json').write_text(json.dumps(dict(sources=sources, frames=len(x), ridge=ridge,
    input='640x320 front and oblique video; RGB area resized to 80x40 jointly',
    output='pixel coordinates in each 320x320 panel, front then oblique, left shoulder/right shoulder/left wrist/right wrist, x then y'),indent=2)+'\n')
