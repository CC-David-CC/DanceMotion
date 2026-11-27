"""Choose an RGB arm path using joint heatmaps and image evidence along both bones."""
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from localize import candidates,describe


def top_points(xy,values):
    scores=values.copy()
    indices=[]
    for _ in range(10):
        i=int(scores.argmax())
        if scores[i]<=0: break
        indices.append(i)
        scores[((xy-xy[i])**2).sum(1)<=5**2]=-1
    if not indices:
        indices=[int(values.argmax())]
    return xy[indices],np.log(np.maximum(values[indices],1e-8))


def connection(a,b,bins,likelihood,height):
    delta=b[None,:,:]-a[:,None,:]
    samples=a[:,None,None,:]+np.linspace(.15,.85,15)[None,None,:,None]*delta[:,:,None,:]
    x,y=np.clip((samples/2).astype(int),0,159).transpose(3,0,1,2)
    length=np.linalg.norm(delta,axis=-1)
    return likelihood[bins[y,x]].mean(axis=2)-np.maximum(length/height-.30,0)*15-(length<4)*4


def estimate(image,model):
    rgb,y,x=candidates(image)
    xy=np.stack((2*x+1,2*y+1),axis=1)
    features=describe(rgb,y,x)
    scores=np.zeros((len(x),4))
    for root in model['roots']:
        node=np.full(len(x),root)
        while True:
            active=np.flatnonzero(model['left'][node]>=0)
            if not len(active): break
            n=node[active]
            left=features[active,model['feature'][n]]<=model['threshold'][n]
            node[active]=np.where(left,model['left'][n],model['right'][n])
        scores+=model['value'][node]
    scores/=len(model['roots'])
    raw=xy[scores.argmax(0)]
    (sh,sp),(el,ep),(wr,wp)=[top_points(xy,scores[:,i]) for i in (3,2,1)]
    r,g,b=(rgb.astype(int)//32).transpose(2,0,1)
    bins=r*64+g*8+b
    height=max(1,2*np.ptp(y))
    upper=connection(sh,el,bins,model['edge_log_ratio'][0],height)
    forearm=connection(el,wr,bins,model['edge_log_ratio'][1],height)
    score=(sp[:,None]+upper)[:,:,None]+(ep[:,None]+forearm+wp)[None,:,:]
    si,ei,wi=np.unravel_index(score.argmax(),score.shape)
    return np.stack([raw,np.stack([raw[0],wr[wi],el[ei],sh[si]])])


if __name__=='__main__':
    weights,inputs=map(Path,sys.argv[1:])
    with np.load(weights) as data: model=dict(data)
    rows=[]
    for file in sorted(inputs.glob('*.png')):
        with Image.open(file) as im: rows.append(estimate(im,model))
    np.save(sys.stdout.buffer,np.stack(rows))
