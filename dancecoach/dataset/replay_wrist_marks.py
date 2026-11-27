"""Replay a Page 6 wrist-mark export on the original synchronized camera frames."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from wrist_patch import track

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / 'observer/single_view'))
from triangulate import reconstruct

folder = here / 'raise-471-projections'
aliases = {'front': 'cam-0488', 'oblique': 'cam-0662'}


def replay(attempt):
    start = attempt['frame']
    if start not in (55, 145, 215):
        raise ValueError('Unknown trial frame')
    marks = {m['camera']: m for m in attempt['measurements']}
    if len(attempt['measurements']) != 2 or set(marks) != set(aliases.values()):
        raise ValueError('Expected one mark in each camera')
    cameras, tracks = {}, {}
    for name, view in aliases.items():
        images = folder / 'rgb-50hz-samples' / view
        capture = json.loads((images / 'capture.json').read_text())
        samples = capture['samples'][start:]
        files = [images / Path(s['filename']).with_suffix('.jpg') for s in samples]
        mark = marks[view]
        if hashlib.sha256(files[0].read_bytes()).hexdigest() != mark['jpeg_sha256']:
            raise ValueError('Seed frame image hash mismatch')
        width, height = capture['design']['resolution_px']
        size = np.array([480, round(480 * height / width)])
        xy = np.asarray(mark['xy'], dtype=float)
        if xy.shape != (2,) or not np.all((xy >= 0) & (xy <= size - 1)):
            raise ValueError('Mark outside image')
        if capture['design']['path'] != 'stationary':
            raise ValueError('Replay requires stationary cameras')
        cameras[name] = dict(resolution=size, projection=capture['projection'],
                             world_to_camera=samples[0]['world_to_camera'])
        tracks[name] = track(files, xy, adaptive=True)

    count = min(map(len, tracks.values()))
    pixels = {name: np.array([r['xy'] for r in rows[:count]]) for name, rows in tracks.items()}
    xyz = reconstruct(pixels, cameras)
    accepted = np.isfinite(xyz).all(axis=1)
    for name, camera in cameras.items():
        matrix = np.asarray(camera['projection']) @ camera['world_to_camera']
        clip = xyz @ matrix[:, :3].T + matrix[:, 3]
        with np.errstate(invalid='ignore', divide='ignore'):
            projected = (1 + clip[:, :2] / clip[:, 3:4] * [1, -1]) * camera['resolution'] / 2
        accepted &= (clip[:, 3] > 0) & (np.linalg.norm(projected - pixels[name], axis=1) <= 3)

    truth = np.load(folder / 'arm-projections.npz')['world_arm_xyz_m'][start:start + count, 2]
    errors = 100 * np.linalg.norm(xyz - truth, axis=1)
    rows = [dict(frame=start+i, accepted=bool(ok), xyz_m=p.tolist() if np.isfinite(p).all() else None,
                 error_cm=float(e) if np.isfinite(e) else None)
            for i, (p, e, ok) in enumerate(zip(xyz, errors, accepted))]
    return dict(seed_frame=start, camera_tracks_relative_to_seed=tracks, stereo=rows,
                future_frames_available=len(samples)-1, future_frames_accepted=int(accepted[1:].sum()),
                future_frames_within_5cm_and_accepted=int((accepted[1:] & (errors[1:] <= 5)).sum()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('export', type=Path)
    parser.add_argument('result', type=Path)
    args = parser.parse_args()
    record = json.loads(args.export.read_text())
    if record['trial'] != 'DanceCoach raise 471 two-view wrist marks v1':
        raise ValueError('Unknown wrist trial')
    cv2.setNumThreads(2)
    result = dict(source_sha256=hashlib.sha256(args.export.read_bytes()).hexdigest(),
                  opencv=cv2.__version__, attempts=[replay(a) for a in record['attempts']])
    args.result.write_text(json.dumps(result, allow_nan=False) + '\n')
