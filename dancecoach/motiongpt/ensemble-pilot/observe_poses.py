"""Frozen full-frame multi-pose inference over anonymous RGB files."""
import sys
import cv2
import numpy as np
import hashlib
import json
from pathlib import Path
import mediapipe as mp
from mediapipe.tasks.python import vision

model=Path('/model.task')
opts=vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),num_poses=10)
joints={'left_shoulder':11,'right_shoulder':12,'left_elbow':13,'right_elbow':14,'left_wrist':15,'right_wrist':16,
        'left_hip':23,'right_hip':24,'left_knee':25,'right_knee':26,'left_ankle':27,'right_ankle':28}
crop_mode='--crops' in sys.argv
gray_mode='--gray-grid' in sys.argv
grid_mode=gray_mode or '--rgb-grid' in sys.argv

def grid_proposals(rgb):
    height,width=rgb.shape[:2]
    size=width//4
    # Half-window overlap includes each interior pixel in several positions.
    for y in np.linspace(0,height-size,int(np.ceil((height-size)/(size/2)))+1,dtype=int):
        for x in np.linspace(0,width-size,int(np.ceil((width-size)/(size/2)))+1,dtype=int):
            yield int(x),int(y),size

def proposals(rgb):
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    hue=hsv[:,:,0].astype(int)
    valid=(hsv[:,:,1]>65)&(hsv[:,:,2]>40)
    pixel_scale=rgb.shape[1]/320
    min_area=16*pixel_scale**2
    while valid.sum()>=min_area:
        hist=np.bincount(hue[valid],minlength=180)
        peak=int(np.argmax(sum(np.roll(hist,k) for k in range(-3,4))))
        distance=np.abs(hue-peak)
        selected=valid & (np.minimum(distance,180-distance)<=8)
        valid &= ~selected
        yy,xx=np.nonzero(selected)
        if len(xx)<min_area:continue
        x0,x1=np.percentile(xx,[1,99])
        y0,y1=np.percentile(yy,[1,99])
        if y1-y0<8*pixel_scale:continue
        size=int(np.ceil(1.48*max(x1-x0,y1-y0)))
        yield int((x0+x1-size)/2),int((y0+y1-size)/2),size

def detect(image,detector,width,height,x0=0,y0=0,scale=1.):
    people=[]
    for person in detector.detect(image).pose_landmarks:
        points={}
        for name,idx in joints.items():
            p=person[idx]
            x=x0+p.x*image.width*scale
            y=y0+p.y*image.height*scale
            if min(p.presence,p.visibility)>=.5 and 0<=p.x<1 and 0<=p.y<1 and 0<=x<width and 0<=y<height:
                points[name]=[x,y]
        people.append(points)
    return people

rows={}
with vision.PoseLandmarker.create_from_options(opts) as detector:
    for path in sorted(Path('/frames').glob('*.png')):
        image=mp.Image.create_from_file(str(path))
        if gray_mode:
            gray=cv2.cvtColor(image.numpy_view(),cv2.COLOR_RGB2GRAY)
            image=mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB))
        people=detect(image,detector,image.width,image.height)
        if crop_mode or grid_mode:
            rgb=image.numpy_view()
            for x,y,size in (grid_proposals(rgb) if grid_mode else proposals(rgb)):
                tile=cv2.getRectSubPix(rgb,(size,size),(x+(size-1)/2,y+(size-1)/2))
                scaled=cv2.resize(tile,(256,256),interpolation=cv2.INTER_LINEAR)
                crop=mp.Image(image_format=mp.ImageFormat.SRGB,data=scaled)
                for pose in detect(crop,detector,image.width,image.height,x,y,size/256):
                    torso=[name for name in ('left_shoulder','right_shoulder','left_hip','right_hip') if name in pose]
                    if len(torso)<3:continue
                    # Suppress duplicate torso estimates from overlapping proposals.
                    duplicate=False
                    for prev in people:
                        shared=[k for k in torso if k in prev]
                        if len(shared)>=3 and np.mean([np.linalg.norm(np.subtract(prev[k],pose[k])) for k in shared])<.08*size:
                            duplicate=True
                            break
                    if not duplicate:people.append(pose)
        rows[path.name]=people
method='IMAGE mode, ten poses maximum per call, full frame. Joint presence and visibility >=0.5.'
if crop_mode:method+=' Additional RGB hue-based square crops resized to 256 px, merged by torso distance.'
if gray_mode:method+=' Grayscale input throughout.'
if grid_mode:method+=' Half-overlapping square grid of width W/4, resized to 256 px.'
print(json.dumps(dict(model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),version=mp.__version__,method=method,rows=rows),allow_nan=False))
