"""Validate recovered arm candidates against recent accepted RGB tracks in both views."""
import argparse

import cv2
import numpy as np

from benchmark import standing
from refine_wrist_pixels import views


def track(previous, current, pixels):
    points=np.asarray(pixels,dtype=np.float32).reshape(-1,1,2)
    options=dict(winSize=(21,21),maxLevel=3)
    forward,ok,_=cv2.calcOpticalFlowPyrLK(previous,current,points,None,**options)
    if not ok.all():
        return None
    backward,ok,_=cv2.calcOpticalFlowPyrLK(current,previous,forward,None,**options)
    if not ok.all() or np.linalg.norm(points-backward,axis=2).max()>2:
        return None
    return forward[:,0]


parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--full-rate',action='store_true',help='Trace all intervening 50 Hz samples.')
full_rate=parser.parse_args().full_rate
for source in (standing/'raise-right',standing/'candidates/right-wave-261125451'):
    for path in sorted(source.glob('*/blender-views/size-test/arm-recovered-predictions.npz')):
        with np.load(path) as data:
            frames=data['frame_indices']
            recovered=data['rescued']
            pixels=np.stack([data[v+'_pixels'] for v in views],axis=1)
        last=None
        accepted=np.zeros(len(frames),dtype=bool)
        max_distance=np.full(len(frames),np.nan)
        for i,frame in enumerate(frames):
            if (pixels[i]<0).any():
                continue
            if recovered[i]:
                if last is not None and frame-frames[last]<=20:
                    distances=[]
                    for j,v in enumerate(views):
                        directory=path.parent/'flow-50hz'/v if full_rate else path.parent/v
                        def image(f):
                            file=directory/f'frame-{f+1:04}.png'
                            loaded=cv2.imread(str(file),cv2.IMREAD_GRAYSCALE)
                            if loaded is None:
                                raise OSError(file)
                            return loaded
                        previous=image(frames[last])
                        estimate=pixels[last,j]
                        sequence=range(frames[last]+1,frame+1) if full_rate else (frame,)
                        for f in sequence:
                            current=image(f)
                            estimate=track(previous,current,estimate)
                            if estimate is None:
                                break
                            previous=current
                        if estimate is None:
                            break
                        distances.append(np.linalg.norm(estimate-pixels[i,j],axis=1).max())
                    if len(distances)==2:
                        max_distance[i]=max(distances)
                        accepted[i]=max_distance[i]<=4
                if not accepted[i]:
                    pixels[i]=-1
                    continue
            last=i
        name='arm-flow-50hz-predictions.npz' if full_rate else 'arm-flow-predictions.npz'
        np.savez_compressed(path.with_name(name),frame_indices=frames,
                            front_pixels=pixels[:,0],oblique_pixels=pixels[:,1],rescued=accepted,
                            max_tracking_discrepancy_px=max_distance)
