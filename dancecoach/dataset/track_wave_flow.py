"""Track exact initial wrist marks through consecutive clean wave frames."""
import json
from pathlib import Path

import cv2
import numpy as np

root = Path(__file__).resolve().parents[1]
folder = root / 'dataset/wave-420-dropouts'
tracks = json.loads((folder / 'dropout-wrist-tracks.json').read_text())['tracks']
video = cv2.VideoCapture(str(root / 'site/10/wave-420-two-views-50hz.mp4'))
ok, first = video.read()
assert ok and first.shape == (640, 320, 3)
previous = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
positions = {view: [tracks[view + '_0'][0]['xy']] for view in ('front', 'oblique')}
frame = 1
while True:
    ok, image = video.read()
    if not ok:
        break
    current = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    for view, offset in [('front', 0), ('oblique', 320)]:
        history = positions[view]
        if len(history) != frame:
            continue
        mark = np.float32(history[-1]).reshape(1, 1, 2)
        point, status, _ = cv2.calcOpticalFlowPyrLK(
            previous[offset:offset+320], current[offset:offset+320], mark, None,
            winSize=(15, 15), maxLevel=2)
        if status.item() and np.all((point >= 0) & (point < 320)):
            history.append(point.ravel().tolist())
    previous = current
    frame += 1
video.release()
assert frame == 230
np.savez_compressed(folder / 'clean-flow-pixels.npz', **positions)
