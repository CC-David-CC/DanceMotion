"""Triangulate frozen pixel predictions with supplied Blender camera matrices."""
import argparse
import json
from pathlib import Path
import numpy as np


def recover(pixels, cameras, fps, minimum_duration_s=0):
    rows = []
    for index, name in enumerate(('front', 'oblique')):
        camera = cameras[name]
        width, height = camera['resolution']
        if 'samples' in camera:
            samples = camera['samples']
            times = [sample['video_s'] for sample in samples]
            if len(times) != len(pixels) or not np.allclose(times, np.arange(len(pixels))/fps):
                raise ValueError('Camera samples must match the video timestamps')
            view = np.array([sample['world_to_camera'] for sample in samples])
        else:
            view = np.array(camera['world_to_camera'])[None]
        p = np.array(camera['projection']) @ view
        u = pixels[:, index, :, 0] * 2 / width - 1
        v = 1 - pixels[:, index, :, 1] * 2 / height
        rows.extend((u[:,:,None]*p[:,None,3]-p[:,None,0], v[:,:,None]*p[:,None,3]-p[:,None,1]))
    _, _, vh = np.linalg.svd(np.stack(rows, axis=2))
    homogeneous = vh[:, :, -1]
    height = homogeneous[:,:,2] / homogeneous[:,:,3]
    events = []
    for side, label in enumerate(('left','right')):
        above = height[:,side+2] > height[:,side]
        edges = np.diff(np.r_[0,above,0])
        for start,end in zip(np.flatnonzero(edges==1), np.flatnonzero(edges==-1)):
            if (end - start) / fps < minimum_duration_s:
                continue
            events.append(dict(side=label, video_start_s=start/fps, video_end_s=end/fps))
    return sorted(events, key=lambda e:e['video_start_s'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pixels', type=Path)
    parser.add_argument('cameras', type=Path)
    parser.add_argument('--fps', type=float, required=True)
    parser.add_argument('--minimum-duration-s', type=float, default=0, help="Minimum continuous shoulder clearance to count as a raise.")
    args = parser.parse_args()
    print(json.dumps(recover(np.load(args.pixels), json.loads(args.cameras.read_text()), args.fps, args.minimum_duration_s), indent=2))
