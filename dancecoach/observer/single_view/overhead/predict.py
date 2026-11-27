"""Infer projected head and left wrist from a directory of RGB frames."""
from pathlib import Path
import sys

import numpy as np
from PIL import Image


def feature(image):
    return np.asarray(image.convert('RGB').resize((40,40),Image.Resampling.BOX), dtype=np.float64).ravel()/255


if __name__ == '__main__':
    weights,frames=map(Path,sys.argv[1:])
    with np.load(weights) as model:
        images=sorted(frames.glob('*.png'))
        if not images:
            raise ValueError('No RGB frames')
        x=[]
        for path in images:
            with Image.open(path) as im:
                x.append(feature(im))
        prediction=((np.asarray(x)-model['center'])@model['coef']+model['bias']).reshape(-1,2,2)
    np.save(sys.stdout.buffer,prediction)
