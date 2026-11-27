"""Match local peak candidates using calibrated reprojection error on synchronized images."""
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from localize import candidates,describe


def peaks(im,model):
    rgb,y,x=candidates(im)
    xy=np.stack([2*x+1,2*y+1],axis=1)
    features=describe(rgb,y,x)
    score=np.zeros((len(x),2))
    for root in model['roots']:
        nodes=np.full(len(x),root)
        while True:
            indices=np.flatnonzero(model['left'][nodes]>=0)
            if not len(indices): break
            n=nodes[indices]
            left=features[indices,model['feature'][n]]<=model['threshold'][n]
            nodes[indices]=np.where(left,model['left'][n],model['right'][n])
        score+=model['value'][nodes]
    output=[]
    for values in score.T:
        weights=values.copy()/len(model['roots'])
        selected=[]
        for _ in range(8):
            i=int(np.argmax(weights))
            if not np.isfinite(weights[i]): break
            selected.append([*xy[i],weights[i]])
            weights[((xy-xy[i])**2).sum(1)<=6**2]=-np.inf
        output.append(np.array(selected))
    return output


def camera_matrix(camera):
    projection=np.array(camera['projection'])@camera['world_to_camera']
    w,h=camera['resolution']
    return np.stack([(projection[0]+projection[3])*w/2,(projection[3]-projection[1])*h/2,projection[3]])


def select(peaks_a,peaks_b,matrices):
    a,b=np.meshgrid(np.arange(len(peaks_a)),np.arange(len(peaks_b)),indexing='ij')
    pairs=np.stack([peaks_a[a.ravel()],peaks_b[b.ravel()]],axis=1)
    eq=[]
    for k,p in enumerate(matrices):
        eq.extend(pairs[:,k,i,None]*p[2]-p[i] for i in range(2))
    _,_,vh=np.linalg.svd(np.stack(eq,axis=1))
    world=vh[:,-1]
    # Reject points at infinity and points behind either camera.
    valid=np.abs(world[:,3])>1e-9
    cost=-np.log(np.maximum(pairs[:,:,2],1e-8)).sum(axis=1)
    for k,p in enumerate(matrices):
        uv=world@p.T
        valid &= (uv[:,2]*world[:,3]>0)
        with np.errstate(divide='ignore',invalid='ignore'):
            err=uv[:,:2]/uv[:,2,None]-pairs[:,k,:2]
        cost+=np.square(err).sum(1)/(2*2.0**2)
    cost[~valid]=np.inf
    if not np.isfinite(cost).any(): raise ValueError('No triangulable peak pairs')
    return pairs[cost.argmin(),:,:2]


if __name__=='__main__':
    folder=Path(sys.argv[1])
    views=('front','low-side')
    calibration=json.loads((folder/'cameras.json').read_text())
    matrices=[camera_matrix(calibration[v]) for v in views]
    with np.load(sys.argv[2]) as weights:
        model=dict(weights)
    rows=[]
    for files in zip(*(sorted((folder/v).glob('*.png')) for v in views),strict=True):
        assert files[0].name==files[1].name
        points=[]
        for f in files:
            with Image.open(f) as im: points.append(peaks(im,model))
        rows.append(np.stack([select(a,b,matrices) for a,b in zip(*points)],axis=1))
    np.save(sys.stdout.buffer,np.stack(rows))
