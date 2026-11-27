"""Fit independent front and oblique image regressors, then evaluate frozen stereo predictions."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

here=Path(__file__).resolve().parent
root=here.parents[1]
sys.path[:0]=[str(root/'observer/single_view'),str(root/'motiongpt')]
from infer_wave_tracker import features, distances, predict
from benchmark import source_id
from run_standing_suite import wave_crossings
from triangulate import reconstruct

views=('front','oblique')
joints=[17,19,21]
def trial(seed):
    if seed=='raise':
        return root/'motiongpt/standing-set/raise-right/standing-controller-50hz-d450-arm-gravity-body0.9-arm1.05-scaled-gains'
    return root/f'motiongpt/standing-set/candidates/right-wave-261125{seed}/standing-controller-50hz-d450'

def video(seed):
    if seed=='raise':
        return root/'site/10/raise-right-two-views.mp4'
    if seed==420:
        return root/'site/10/wave-420-two-views-50hz.mp4'
    return here/f'wave-{seed}-50hz.mp4'

def calibration(seed):
    return json.loads((trial(seed)/'blender-views/calibration-and-joints.json').read_text())['views']

def crossings(pose):
    arm=pose[:,2]-pose[:,0]
    return [frames for _,frames in wave_crossings(arm[:,0],arm[:,2]>0)]

def fit(x,y):
    model={}
    for i,v in enumerate(views):
        center=x[:,i].mean(axis=0)
        support=x[:,i]-center
        d=distances(support,support)
        bandwidth=np.median(d[d>0])
        gram=np.exp(-d/bandwidth)
        target=y[:,i].reshape(len(x),-1)
        bias=target.mean(axis=0)
        alpha=np.linalg.solve(gram+.003*np.eye(len(x)),target-bias)
        model.update({v+'_center':center,v+'_support':support,v+'_bandwidth':bandwidth,v+'_alpha':alpha,v+'_bias':bias})
    return model


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--four-sources',action='store_true')
    parser.add_argument('--include-raise',action='store_true')
    args=parser.parse_args()
    expanded=args.four_sources or args.include_raise
    prefix='wave-kernel-four' if expanded else 'wave-kernel'
    train=(481,482,483,453) if expanded else (481,482,483)
    if args.include_raise:
        train+=('raise',)
        prefix='wave-kernel-with-raise'
    test=(420,451)
    hashes={s:source_id(trial(s).parent) for s in train+test}
    assert len(set(hashes.values()))==len(hashes)
    xs=[];ys=[]
    for trial_index,seed in enumerate(train):
        x=features(video(seed))
        cams=calibration(seed)
        y=np.stack([np.asarray(cams[v]['pixels'])[:,joints] for v in views],axis=1)
        if seed=='raise':
            y=y[::10]
        assert len(x)==len(y)
        ticks=np.arange(0,len(x),3)
        if expanded:
            count=67 if trial_index==3 else 68
            if args.include_raise:
                count=35 if seed=='raise' else 59
            ticks=np.linspace(0,len(x)-1,count).round().astype(int)
            assert len(set(ticks))==count
        xs.append(x[ticks]);ys.append(y[ticks])
    x=np.concatenate(xs);y=np.concatenate(ys)
    model=fit(x,y)
    weights=here/(prefix+'-weights.npz')
    np.savez_compressed(weights,**model)
    predictions={}
    with np.load(weights) as model:
        for seed in test:
            x=features(video(seed))
            inputs=predict(x,model)
            for v,pts in inputs.items():
                predictions[f'{seed}_{v}_pixels']=pts
            cams={v:{k:c[k] for k in ('resolution','projection','world_to_camera')} for v,c in calibration(seed).items()}
            predictions[str(seed)]=reconstruct(inputs,cams)
    np.savez_compressed(here/(prefix+'-predictions.npz'),**predictions)
    report=dict(train=train,test=test,source_hashes=hashes,training_frames=len(y),weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),results={})
    for seed in test:
        with np.load(trial(seed)/'motion.npz') as f:
            truth=f['positions_y_up'][:,joints][:,:,[0,2,1]].copy()
        truth[:,:,1]*=-1
        pred=predictions[str(seed)]
        report['results'][seed]={}
        for hz,stride in [(50,1),(5,10)]:
            error=100*np.linalg.norm((pred-truth)[::stride,2],axis=1)
            report['results'][seed][hz]=dict(frames=len(error),mean_wrist_cm=float(error.mean()),p95_wrist_cm=float(np.percentile(error,95)),
                truth_crossings=crossings(truth[::stride]),estimated_crossings=crossings(pred[::stride]))
    (here/(prefix+'-results.json')).write_text(json.dumps(report,indent=2)+'\n')
