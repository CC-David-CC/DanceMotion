"""Train view-specific fusion heads and compare against the shared head on identical deliveries."""
import argparse
import hashlib
import json

import numpy as np

from benchmark import features, folder, source_id, standing
from train_fusion import inputs, truth
from triangulate import reconstruct

views = ('front', 'oblique')
seed = 261126


def fit_heads(training_rows, prefix):
    with np.load(training_rows) as rows:
        x, y = rows['features'], rows['targets_y_up_m']
    heads = {}
    masks = x[:,8].astype(int) + 2*x[:,18].astype(int)
    for mask in (1,2,3):
        batch, target = x[masks==mask], y[masks==mask]
        center, bias = batch.mean(0), target.mean(0)
        batch = batch-center
        coef = np.linalg.solve(batch.T@batch + .01*np.eye(batch.shape[1]),batch.T@(target-bias))
        heads[f'coef_{mask}'] = coef
        heads[f'bias_{mask}'] = bias-center@coef
    np.savez_compressed(folder/f'{prefix}-heads.npz',**heads)
    return heads


def received_indices(delays, dropped):
    latest = -1
    result = np.full(len(delays),-1)
    for t in range(len(delays)):
        for i in range(max(0,t-4),t+1):
            if not dropped[i] and i+delays[i]==t:
                latest=max(latest,i)
        if latest>=0 and t-latest<=4:
            result[t]=latest
    return result


def expanded_rows(observer, train_ids, path):
    rng=np.random.default_rng(seed)
    features_in,targets,indices=[],[],[]
    sources=['raise-left-261125470','raise-right-261125471',
             'right-wave-261125453','right-wave-261125481','right-wave-261125482','right-wave-261125483']
    trials=[next((standing/'candidates'/name).glob('*/paired.mp4')).parent for name in sources]
    controller='standing-controller-50hz-d450-world-arms2x'
    trials.extend([standing/'held-out-raises/raise-left'/controller,standing/'raise-right'/controller])
    for source_index,trial in enumerate(trials):
        train_ids.add(source_id(trial.parent))
        y=truth(trial).reshape(-1,12)
        t=np.arange(len(y))
        panels=[]
        for v in range(2):
            x=features(trial/'paired.mp4',v)
            panels.append(((x-observer['mean'])@observer['coef']+observer['intercept']).reshape(-1,4,2))
        for subset in ((1,1),(0,1),(1,0)):
            for lagged in (0,1):
                for delay in range(5):
                    delays=[0,0]
                    delays[lagged]=delay
                    present=(rng.random((2,len(y)))>=.02)&np.array(subset)[:,None].astype(bool)
                    x=inputs(panels,delays,present)
                    valid=(x[:,8]+x[:,18])>0
                    features_in.append(x[valid])
                    targets.append(y[valid])
                    selected=np.where(x[valid][:,[8,18]]>0,t[valid,None]-delays,-1)
                    indices.append(np.column_stack((np.full(valid.sum(),source_index),t[valid],selected)))
    np.savez_compressed(path,features=np.concatenate(features_in),targets_y_up_m=np.concatenate(targets),
                        source_target_front_oblique_indices=np.concatenate(indices),
                        trials=np.array([str(trial.relative_to(standing)) for trial in trials]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--expanded', action='store_true')
    expanded=parser.parse_args().expanded
    prefix='expanded-async-fusion' if expanded else 'async-fusion'
    training_rows=folder/('expanded-fusion-training-rows.npz' if expanded else 'fusion-training-rows.npz')
    train_ids = {source_id(standing/skill) for skill in ('raise-left','raise-right')}
    rng = np.random.default_rng(seed)
    rows = {}
    arrays = {}
    observer_path=folder/('eight-sources-weights.npz' if expanded else 'weights.npz')
    with np.load(observer_path) as a, np.load(folder/'fusion-weights.npz') as b:
        observer, shared = dict(a), dict(b)
    if expanded:
        expanded_rows(observer,train_ids,training_rows)
    heads=fit_heads(training_rows,prefix)
    for skill in ('raise-left','raise-right'):
        directory = standing/('candidates/raise-left-261125461' if skill=='raise-left' else 'held-out-raises/raise-right')
        assert source_id(directory) not in train_ids
        trial = directory/'standing-controller-50hz-d450-world-arms2x'
        world = truth(trial)
        with np.load(trial/'motion.npz') as motion:
            times=motion['time_s']
            np.testing.assert_allclose(np.diff(times),.02,atol=1e-6)
        cameras=json.loads((trial/'blender-views/calibration-and-joints.json').read_text())['views']
        video = trial/'paired.mp4'
        pixels=[]
        for panel in range(2):
            x = features(video,panel)
            pixels.append(((x-observer['mean'])@observer['coef']+observer['intercept']).reshape(-1,4,2))
        t = np.arange(len(world))
        arrays[skill+'_truth_y_up_m']=world
        arrays[skill+'_time_s']=times
        delays=rng.integers(1,5,size=(2,len(t)))
        drops=rng.random((2,len(t)))<.02
        arrays[skill+'_delayed_delivery_frames']=delays
        arrays[skill+'_drop_mask']=drops
        arrays[skill+'_frozen_observer_pixels']=np.asarray(pixels)
        for name in ('clean','front_delayed','oblique_delayed','front_only','oblique_only'):
            arriving=[]
            for v,cam in enumerate(views):
                available = not (name.endswith('_only') and not name.startswith(cam))
                lag=delays[v] if name==cam+'_delayed' else np.zeros_like(t)
                lost=drops[v] if name!='clean' else np.zeros(len(t),bool)
                arriving.append(received_indices(lag,lost) if available else np.full(len(t),-1))
            ids=np.asarray(arriving)
            present=ids>=0
            for v,cam in enumerate(views):
                current=t[present[v]]
                selected=ids[v,present[v]]
                assert np.all((current-selected>=0)&(current-selected<=4))
                if name==cam+'_delayed':
                    assert np.all(selected+delays[v,selected]<=current)
                if name!='clean':
                    assert not drops[v,selected].any()
            x=inputs(pixels,np.where(present,t-ids,0),present)
            mask=present[0].astype(int)+2*present[1].astype(int)
            valid=mask>0
            specific=np.full((len(t),12),np.nan)
            for m in (1,2,3):
                specific[mask==m]=x[mask==m]@heads[f'coef_{m}']+heads[f'bias_{m}']
            calibrated=specific.copy()
            paired=mask==3
            if np.any(paired):
                observed={cam:pixels[v][ids[v,paired]] for v,cam in enumerate(views)}
                blender=reconstruct(observed,cameras)
                # Blender XYZ is simulation (X, -Z, Y).
                y_up=blender[:,:,[0,2,1]].copy()
                y_up[:,:,2]*=-1
                calibrated[paired]=y_up.reshape(-1,12)
            baseline=(x-shared['mean'])@shared['coef']+shared['intercept']
            key=skill+'_'+name
            arrays[key+'_source_frames']=ids
            row=dict(trial=str(trial.relative_to(standing)),target_frames=len(t),measured_frames=int(valid.sum()),source_sha256=source_id(directory))
            wrist=2 if skill=='raise-left' else 3
            methods=[('view_specific',specific),('calibrated',calibrated)]
            if not expanded:
                methods.append(('shared',baseline))
            for label,out in methods:
                pose=out.reshape(world.shape)
                pose[~valid]=np.nan
                error=np.linalg.norm(pose[valid,wrist]-world[valid,wrist],axis=-1)
                row[label]=dict(wrist_mean_m=float(error.mean()),wrist_p95_m=float(np.percentile(error,95)))
                arrays[key+'_'+label+'_y_up_m']=pose
            rows[key]=row
    np.savez_compressed(folder/f'{prefix}-evaluation.npz',**arrays)
    report=dict(seed=seed,training_rows_sha256=hashlib.sha256(training_rows.read_bytes()).hexdigest(),
                observer_sha256=hashlib.sha256(observer_path.read_bytes()).hexdigest(),train_source_hashes=sorted(train_ids),conditioning='latest available past capture through four frames old',
                rate_hz=50,lag_frames=[1,2,3,4],drop_probability=.02,results=rows)
    (folder/f'{prefix}-results.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
