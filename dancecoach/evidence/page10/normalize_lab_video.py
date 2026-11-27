"""Canonical framing for one visible dancer on the uniform synthetic backdrop."""
import cv2
import numpy as np


def normalized_features(path):
    cap = cv2.VideoCapture(str(path))
    transforms = []
    samples = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[:2] != (640,320):
                raise ValueError("Expected two vertically stacked 320-pixel square views")
            pair = []
            for i, panel in enumerate(np.vsplit(frame, 2)):
                gray = cv2.cvtColor(panel, cv2.COLOR_BGR2GRAY)
                if not samples:
                    background = float(np.median(gray[:, :4]))
                    y,x = np.where(np.abs(gray.astype(float)-background) > 24)
                    if not len(y) or np.ptp(y) < 10:
                        raise ValueError("Cannot measure visible dancer height on first frame")
                    height = float(np.ptp(y)+1)
                    feet = x[y >= y.max()-0.08*height]
                    scale = 224.0/height
                    offset = np.array([160.,280.]) - scale * np.array([(feet.min()+feet.max())/2,y.max()])
                    transforms.append((scale,offset,background))
                scale,offset,background = transforms[i]
                matrix = np.column_stack((np.eye(2)*scale,offset))
                canonical = cv2.warpAffine(gray,matrix,(320,320),borderValue=background)
                pair.append(cv2.resize(canonical,(64,64),interpolation=cv2.INTER_AREA).ravel())
            samples.append(pair)
    finally:
        cap.release()
    if not samples:
        raise ValueError(f"No readable video frames in {path}")
    return np.asarray(samples,dtype=np.float32)/255, transforms
