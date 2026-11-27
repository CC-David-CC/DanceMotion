"""Observe six 320px replay panels from decoded RGB, without access to trial records."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from scipy.ndimage import label, center_of_mass


def joint_dots(frame):
    # Each panel marks hips, knees and ankles with the same gold paint.
    r, g, b = frame.astype(float).transpose(2, 0, 1)
    mask = (r > 175) & (g > 130) & (r-b > 65) & (r > g)
    regions, n = label(mask)
    ids = np.flatnonzero(np.bincount(regions.ravel(), minlength=n+1)[1:] >= 12) + 1
    if len(ids) != 6:
        return None
    points = sorted(center_of_mass(mask, regions, ids))
    return np.array([sorted(pair, key=lambda p:p[1]) for pair in (points[:2],points[2:4])])[:,:,::-1]


def observe(video, model):
    rate = Fraction(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
                                            'stream=r_frame_rate','-of','csv=p=0',str(video)],text=True).strip())
    if rate not in (5,50):
        raise ValueError('Expected 5 or 50 fps replay')
    stride = int(rate/5)
    pixels = subprocess.check_output(['ffmpeg','-v','error','-i',str(video),'-vf',f'select=not(mod(n\\,{stride}))',
                                      '-fps_mode','passthrough','-pix_fmt','rgb24','-f','rawvideo','-'])
    frames = np.frombuffer(pixels,np.uint8).reshape(-1,640,960,3)
    options = vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),num_poses=1)
    samples = []
    with vision.PoseLandmarker.create_from_options(options) as estimator:
        for i, frame in enumerate(frames):
            for col, build in enumerate(('torso','shin','thigh')):
                for row, view in enumerate(('front','oblique')):
                    panel = np.ascontiguousarray(frame[row*320:(row+1)*320,col*320:(col+1)*320])
                    detection = estimator.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=panel))
                    pose = None
                    if detection.pose_landmarks:
                        pts = detection.pose_landmarks[0][23:27]
                        if all(min(p.visibility,p.presence)>=.5 and 0<=p.x<=1 and 0<=p.y<=1 for p in pts):
                            pose = np.array([[320*p.x,320*p.y] for p in pts]).reshape(2,2,2)
                    dots = joint_dots(panel)
                    samples.append(dict(frame=i*stride,video_s=i/5,build=build,view=view,
                                        pose=None if pose is None else pose.tolist(),
                                        dots=None if dots is None else dots.tolist()))
    return dict(video_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),
                model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),samples=samples)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('video','model','output'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(observe(args.video,args.model),separators=(',',':'))+'\n')
