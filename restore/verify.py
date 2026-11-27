import numpy as np,sys
def features(rgb):
    # Input axes are room, time, camera, height, width, colour.
    grey=rgb.mean(axis=-1,dtype=np.float32)/255
    coarse=grey.reshape(*grey.shape[:3],16,3,16,4).mean(axis=(4,6))
    change=coarse-coarse[:,:1]
    return np.concatenate([coarse.reshape(-1,256),change.reshape(-1,256)],axis=1)
with np.load('weights.npz') as w:
    mean,coef,bias=(w[k] for k in ('mean','coef','bias'))
with np.load(sys.argv[1]) as p:
        rgb=p['rgb'][0,::10];pred=((features(rgb[None])-mean)@coef+bias).reshape(*rgb.shape[:2],2,2)
        cams=(p['K_rgb'][0]@p['cv'][0])[::10]
        heights=[]
        for xy,P in zip(pred,cams):
            z=[]
            for j in range(2):
                eq=xy[:,j,:,None]*P[:,None,2,:]-P[:,:2,:]
                h=np.linalg.svd(eq.reshape(-1,4))[2][-1];z.append(h[2]/h[3])
            heights.append(100*(z[1]-z[0]))
expected=np.load('b-predicted.npy')
np.testing.assert_allclose(heights,expected,atol=1e-6,rtol=0)
print(len(heights),max(abs(expected-heights)),np.__version__)
