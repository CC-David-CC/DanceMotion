"""Score foreground patches for projected head and left wrist centers."""
from pathlib import Path
import sys

import numpy as np
from PIL import Image


def candidates(image):
    rgb=np.asarray(image.convert('RGB').resize((160,160),Image.Resampling.BOX))
    y,x=np.nonzero(rgb.max(axis=2)>35)
    return rgb,y,x


def describe(rgb,y,x):
    columns=[]
    for radius in (0,1,3,7,13):
        offsets=[(0,0)] if radius==0 else [(dy,dx) for dy in (-radius,0,radius) for dx in (-radius,0,radius) if dx or dy]
        for dy,dx in offsets:
            columns.append(rgb[np.clip(y+dy,0,159),np.clip(x+dx,0,159)])
    return np.concatenate(columns,axis=1)


def locate(image,model):
    rgb,y,x=candidates(image)
    if not len(y):
        raise ValueError('Empty rendered foreground')
    features=describe(rgb,y,x)
    scores=np.zeros((len(x),2))
    for root in model['roots']:
        node=np.full(len(x),root)
        while True:
            active=np.flatnonzero(model['left'][node]>=0)
            if not len(active): break
            n=node[active]
            choose=features[active,model['feature'][n]]<=model['threshold'][n]
            node[active]=np.where(choose,model['left'][n],model['right'][n])
        scores+=model['value'][node]
    peak=scores.argmax(axis=0)
    return np.stack((2*x[peak]+1,2*y[peak]+1),axis=1)


if __name__=='__main__':
    weight_path,input_folder=map(Path,sys.argv[1:])
    with np.load(weight_path) as data:
        model=dict(data)
    rows=[]
    for path in sorted(input_folder.glob('*.png')):
        with Image.open(path) as im:
            rows.append(locate(im,model))
    np.save(sys.stdout.buffer,np.stack(rows))
