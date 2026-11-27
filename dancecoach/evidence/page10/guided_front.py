"""Localize arm joints in front images using templates and a calibrated oblique view."""
import cv2
import numpy as np


def predict(images,observed,bank,matrix):
    radius=bank[0][0].shape[0]//2
    unguided=np.full_like(observed,np.nan)
    guided=unguided.copy()
    yy,xx=np.mgrid[radius:320-radius,radius:320-radius]
    for t,image in enumerate(images):
        for j,templates in enumerate(bank):
            scores=np.maximum.reduce([cv2.matchTemplate(image,patch,cv2.TM_CCOEFF_NORMED) for patch in templates])
            y,x=np.unravel_index(scores.argmax(),scores.shape)
            unguided[t,j]=[x+radius,y+radius]
            if np.isfinite(observed[t,j]).all():
                a,b,c=np.r_[observed[t,j],1.]@matrix
                distance=abs(a*xx+b*yy+c)/np.hypot(a,b)
                scores[distance>8]=-np.inf
                if np.isfinite(scores).any():
                    y,x=np.unravel_index(scores.argmax(),scores.shape)
                    guided[t,j]=[x+radius,y+radius]
    return unguided,guided
