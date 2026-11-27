"""Retain the 50 Hz source images between prior observations and recovery candidates."""
import subprocess
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from benchmark import standing
from refine_wrist_pixels import views


def render(path):
    with np.load(path) as run:
        selected=run['frame_indices'][run['rescued']]
    frames=sorted({i for f in selected for i in range(max(0,f-20),f+1)})
    trial=path.parents[2]
    out=path.parent/'flow-50hz'
    video=trial/'paired.mp4'
    for view in views:
        (out/view).mkdir(parents=True,exist_ok=True)
    if video.exists():
        cap=cv2.VideoCapture(str(video))
        try:
            for f in frames:
                cap.set(cv2.CAP_PROP_POS_FRAMES,f)
                ok,image=cap.read()
                if not ok: raise OSError(video)
                for i,v in enumerate(views):
                    if not cv2.imwrite(str(out/v/f'frame-{f+1:04}.png'),image[:,320*i:320*(i+1)]):
                        raise OSError(out/v)
        finally:
            cap.release()
    else:
        for view in views:
            missing=[f for f in frames if not (out/view/f'frame-{f+1:04}.png').exists()]
            if missing:
                with (out/f'{view}.log').open('w') as log:
                    subprocess.run(['blender','-t','2','-b',str(path.parents[1]/f'{view}.blend'),'-o',
                                    str(out/view/'frame-####'),'-F','PNG','-f',','.join(str(f+1) for f in missing)],
                                   stdout=log,stderr=subprocess.STDOUT,check=True)
    for f in frames:
        for view in views:
            assert (out/view/f'frame-{f+1:04}.png').is_file()
    return len(frames)*2

paths=list(standing.glob('**/size-test/arm-recovered-predictions.npz'))
with ThreadPoolExecutor(max_workers=2) as pool:
    print(sum(pool.map(render,paths)), 'retained images')
