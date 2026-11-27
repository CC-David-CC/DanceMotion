"""Select ridge features and regularization by holding out entire training motions."""
from pathlib import Path
import json
import numpy as np

from learn_elevation import inputs, read, training, bank, clearance, source_hash

weights_file=bank/'grouped-elevation.npz'


def features(x,center,scale,quadratic):
    z=(x-center)/scale
    if quadratic:
        a,b=np.triu_indices(z.shape[-1])
        z=np.concatenate([z,z[...,a]*z[...,b]],axis=-1)
    return z


def predict(model,x):
    if x is None:
        return None
    return np.clip(features(x,model['center'],model['scale'],model['quadratic'])@model['weights']+model['bias'],-1,1)


def fit(x,y,groups,quadratic,penalty):
    # Keep a long clip or an extra body rendering from dominating the fit.
    counts={g:sum(groups==g) for g in set(groups)}
    w=np.array([1/counts[g] for g in groups])
    w/=w.sum()
    center=w@x
    scale=np.sqrt(w@(x-center)**2).clip(.001)
    z=features(x,center,scale,quadratic)
    bias=w@y
    zm=w@z
    z-=zm
    coef=np.linalg.solve((z.T*w)@z+penalty*np.eye(z.shape[1]),(z.T*w)@(y-bias))
    return dict(weights=coef,bias=bias-zm@coef,quadratic=quadratic,center=center,scale=scale)


if __name__=='__main__':
    xs,ys,groups=[],[],[]
    captures={}
    for (clip,tick,side),x in inputs(training):
        if x is None:
            continue
        if clip not in captures:
            seed=read(training/clip/'capture/scene.json')['source']['seed']
            source=(clearance/f'clearance-{seed}' if clip.startswith('clearance') else training/f'raise-training-{seed}')/'motion.npz'
            with np.load(training/clip/'capture/mesh.npz') as saved:
                captures[clip]=(source_hash(source),saved['xyz'][:,0])
        group,xyz=captures[clip]
        arm=xyz[tick,[16+side,18+side,20+side]]
        ys.append((arm[2,2]-arm[0,2])/np.linalg.norm(np.diff(arm,axis=0),axis=1).sum())
        xs.append(x)
        groups.append(group)
    x,y,g=np.array(xs),np.array(ys),np.array(groups)
    candidates=[]
    for quad in [False,True]:
        for penalty in [.001,.01,.1,1.]:
            errors=[]
            for held in np.unique(g):
                test=g==held
                model=fit(x[~test],y[~test],g[~test],quad,penalty)
                errors.append(float(np.mean(np.abs(predict(model,x[test])-y[test]))))
            candidates.append(dict(quadratic=quad,penalty=penalty,mean_motion_mae=np.mean(errors),motion_errors=errors))
    best=min(candidates,key=lambda c:c['mean_motion_mae'])
    model=fit(x,y,g,best['quadratic'],best['penalty'])
    np.savez(weights_file,**model,source_hashes=np.unique(g),penalty=best['penalty'],observations=len(y))
    weights_file.with_suffix('.json').write_text(json.dumps(dict(training_hashes=np.unique(g).tolist(),candidates=candidates,selected=best),indent=2)+'\n')
    print(len(y),len(np.unique(g)),best)
