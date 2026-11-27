"""Fuse four RGB landmarks using recovered moving and fixed cameras in the same room."""
from pathlib import Path
import hashlib
import cv2
import numpy as np

from recover_marked_room import detect, pose

root = Path(__file__).resolve().parent
room = root / "single_view/moving-sweep/marked-room"
out = root.parent / "evidence/page8"
checkpoint = root / "single_view/azimuth-both-weights.npz"


def projection(camera, K):
    return K @ np.column_stack((cv2.Rodrigues(camera[:3])[0], camera[3:]))


def predict(path, indices, weights):
    rows = []
    stream = cv2.VideoCapture(str(path))
    rate = stream.get(cv2.CAP_PROP_FPS)
    wanted = set(indices)
    for i in range(1, max(indices)+1):
        ok, frame = stream.read()
        if not ok:
            raise ValueError(f"Missing frame {i} in {path}")
        if i in wanted:
            b, g, r = frame.astype(np.int16).transpose(2, 0, 1)
            mask = cv2.dilate(((r-g>35) & (b-g>35)).astype(np.uint8), np.ones((3,3),np.uint8))
            rgb = cv2.cvtColor(cv2.inpaint(frame, mask, 3, cv2.INPAINT_TELEA), cv2.COLOR_BGR2RGB)
            rows.append(cv2.resize(rgb, (40,40), interpolation=cv2.INTER_AREA).ravel())
    stream.release()
    x = np.asarray(rows) / 255
    return ((x-weights['mean']) @ weights['coef'] + weights['intercept']).reshape(-1,4,2), rate


with np.load(checkpoint) as archive:
    weights = dict(archive)
for side, directory in [('right',room), ('left',room/'left-trial')]:
    fixed = directory / 'fixed-oblique'
    with np.load(out/f'{side}-room.npz') as estimate:
        K = estimate['intrinsics']
        frames = estimate['frame']
        moving = estimate['world_to_camera_rotvec_translation']
        anchor = pose(estimate['points_first_camera_m'], detect(fixed/'frame-0001.png'), K)
    fixed_projection = projection(anchor, K)
    pixels, rate = predict(directory/'raise.mp4', frames, weights)
    other, fixed_rate = predict(fixed/'raise.mp4', frames, weights)
    if rate != fixed_rate:
        raise ValueError("Different capture rates")
    sequence = []
    for cam, a, b in zip(moving, pixels, other):
        xyzw = cv2.triangulatePoints(projection(cam, K), fixed_projection, a.T, b.T)
        sequence.append((xyzw[:3]/xyzw[3]).T)
    np.savez_compressed(out/f'{side}-session.npz', points_first_camera_m=sequence,
                        moving_pixels=pixels, fixed_pixels=other, fixed_camera=anchor,
                        frame=frames, time_s=frames/rate, landmarks=['left_shoulder','right_shoulder','left_wrist','right_wrist'],
                        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
