"""Fit matched-budget camera conditions and persist RGB-only predictions."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

here=Path(__file__).resolve().parent
page=here.parents[1]
root=page.parents[1]
sys.path.insert(0,str(page))
from train_wave_tracker import features,fit,predict,trial,source_id

train=(481,482,483,453)
test=(420,451)
source_hashes={seed:source_id(trial(seed).parent) for seed in train+test}
assert len(set(source_hashes.values()))==6
def capture(seed,angle):
    return here/(str(seed) if angle==90 else f'{seed}-angle{angle}')

def project(world,c):
    matrix=np.asarray(c['projection'])@c['world_to_camera']
    clip=world@matrix[:,:3].T+matrix[:,3]
    return (1+clip[:,:,:2]/clip[:,:,3,None]*[1,-1])*np.asarray(c['resolution'])/2

if __name__=='__main__':
    bank={k:[] for k in ('known','diverse')}
    selection=[]
    for number,seed in enumerate(train):
        trial_path=trial(seed)
        with np.load(trial_path/'motion.npz') as m:
            world=m['positions_y_up'][::5,[17,19,21]][:,:,[0,2,1]]*[1,-1,1]
        images={};labels={}
        for angle in (0,90):
            folder=capture(seed,angle)
            cams=json.loads((folder/'cameras.json').read_text())['views']
            images[angle]=features(folder/'capture.mp4')
            labels[angle]=np.stack([project(world,cams[v]) for v in ('front','oblique')],axis=1)
            assert len(images[angle])==len(world)
        choose=(np.arange(len(world))+number)%2==1
        selection.append(dict(seed=seed,ticks=(5*np.arange(len(world))).tolist(),diverse_oblique_deg=(90*choose.astype(int)).tolist()))
        for name in bank:
            x,y=images[0].copy(),labels[0].copy()
            if name=='diverse':
                x[choose,1]=images[90][choose,1]
                y[choose,1]=labels[90][choose,1]
            bank[name].append((x,y))
    predictions={};weights={}
    for name,rows in bank.items():
        x,y=(np.concatenate(series) for series in zip(*rows))
        model=fit(x,y)
        path=here/(name+'-weights.npz')
        np.savez_compressed(path,**model)
        weights[name]=hashlib.sha256(path.read_bytes()).hexdigest()
        for seed in test:
            for angle in (0,65,90):
                video=(root/'site/10/wave-420-two-views-50hz.mp4' if seed==420 else page/f'wave-{seed}-50hz.mp4') if angle==0 else capture(seed,angle)/'capture.mp4'
                for v,p in predict(features(video),model).items():
                    predictions[f'{name}_{seed}_{angle}_{v}']=p
    np.savez_compressed(here/'training-test-predictions.npz',**predictions)
    (here/'training.json').write_text(json.dumps(dict(selection=selection,train=train,test=test,source_hashes=source_hashes,
        samples_per_head=len(x),weights=weights,predictions_sha256=hashlib.sha256((here/'training-test-predictions.npz').read_bytes()).hexdigest()),indent=2)+'\n')
