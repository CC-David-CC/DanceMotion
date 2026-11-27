"""Analyze a private recording in presentation order using its saved frame timeline."""
import json
import sys
import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision
from serve import MODEL, arm_candidates


def main():
    times=json.load(sys.stdin)
    cap=cv2.VideoCapture(sys.argv[1])
    if not cap.isOpened():
        raise ValueError('Cannot decode recording')
    opts=vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),num_poses=2)
    observations=[]
    next_t=0
    with vision.PoseLandmarker.create_from_options(opts) as observer:
        for i,t in enumerate(times):
            if not cap.grab():
                raise ValueError('Recording ended before the saved timeline')
            if t+1e-6<next_t:
                continue
            ok,image=cap.retrieve()
            if not ok:
                raise ValueError('Missing decoded frame')
            h,w=image.shape[:2]
            scale=min(1,480/max(h,w))
            rgb=cv2.cvtColor(cv2.resize(image,(max(1,round(w*scale)),max(1,round(h*scale)))),cv2.COLOR_BGR2RGB)
            candidates=arm_candidates(observer,rgb)
            points=candidates[0] if len(candidates)==1 else {}
            # A missing sampling slot interrupts a raise spanning a video timestamp gap.
            slot=int((t+1e-6)*10)
            observations.append(dict(id=str(i),frame=slot,pose_detected=bool(candidates),candidates=candidates,points=points,size=list(rgb.shape[1::-1])))
            next_t=(slot+1)/10
    if cap.grab():
        raise ValueError('Extra decoded frames')
    print(json.dumps(observations))


if __name__=='__main__':
    main()
