"""Measure a bend from a fixed view with a known upright first sample."""
import argparse
import hashlib
import json
from math import dist
from pathlib import Path
import subprocess

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision


def measure(frames):
    rows = []
    bends = []
    baseline = None
    start = None
    for i, points in enumerate(frames):
        row = dict(id=f'sample-{i}', capture_s=i / 5, available_s=i / 5)
        rows.append(row)
        if len(points) != 4:
            start = None
            continue
        lh, rh, lk, rk = points
        hip = (lh[1] + rh[1]) / 2
        gap = abs(lk[0] - rk[0])
        row.update(hip_y_pct=round(100 * hip / 270, 2), knee_gap_pct=round(100 * gap / 480, 2))
        if i == 0:
            thigh = (dist(lh, lk) + dist(rh, rk)) / 2
            if thigh > 0:
                baseline = hip, gap, thigh
        if baseline is None:
            continue
        drop = (hip - baseline[0]) / baseline[2]
        widening = (gap - baseline[1]) / baseline[2]
        row.update(hip_drop_thigh_lengths=round(drop, 4), knee_widening_thigh_lengths=round(widening, 4))
        if start is None and min(drop, widening) >= 0.15:
            start = peak = row
        if start is not None:
            if drop > peak['hip_drop_thigh_lengths']:
                peak = row
            if max(abs(drop), abs(widening)) <= 0.12:
                bends.append(dict(id=f'bend-{len(bends)+1}', label='Bend and return',
                                  capture_s=start['capture_s'], end_s=row['capture_s'], available_s=row['capture_s'],
                                  deepest_sample_s=peak['capture_s'], hip_drop_thigh_lengths=peak['hip_drop_thigh_lengths']))
                start = None
    return rows + bends


def main(video, model, output):
    pixels = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', str(video), '-vf', 'fps=5,scale=480:270',
                                      '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-'])
    options = vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(model)), num_poses=1)
    frames = []
    with vision.PoseLandmarker.create_from_options(options) as observer:
        for frame in np.frombuffer(pixels, np.uint8).reshape(-1, 270, 480, 3):
            result = observer.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=frame))
            landmarks = result.pose_landmarks[0][23:27] if result.pose_landmarks else []
            frames.append([(p.x * 480, p.y * 270) for p in landmarks
                           if min(p.visibility, p.presence) >= .5 and 0 <= p.x <= 1 and 0 <= p.y <= 1])
    records = measure(frames)
    output.write_text(json.dumps(records, indent=2) + '\n')
    for scale in (.65, 1.35):
        scaled = measure([[(x*scale+18, y*scale-7) for x,y in frame] for frame in frames])
        for a,b in zip(records, scaled, strict=True):
            assert {k:v for k,v in a.items() if not k.endswith('_pct')} == {k:v for k,v in b.items() if not k.endswith('_pct')}
    print(hashlib.sha256(model.read_bytes()).hexdigest(), [r for r in records if 'end_s' in r])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('video', 'model', 'output'):
        parser.add_argument(name, type=Path)
    main(**vars(parser.parse_args()))
