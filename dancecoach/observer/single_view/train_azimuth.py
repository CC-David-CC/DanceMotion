"""Extend the bilateral observer's training views and score the reserved azimuth."""
from benchmark import folder, root, standing, observations, features, joints, source_id
import json
import numpy as np

import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--both-sides", action="store_true")
parser.add_argument("--extra-performances", action="store_true")
parser.add_argument("--wave-source", action="store_true", help="Include the independently generated five-excursion pose sequence.")
parser.add_argument("--high-waves", action="store_true", help="Add three high wrist trajectories to the five-source benchmark.")
args = parser.parse_args()
if args.high_waves:
    args.wave_source = True
if args.wave_source:
    args.extra_performances = True
both = args.both_sides or args.extra_performances
prefix = "azimuth-both" if both else "azimuth"
if args.extra_performances:
    prefix = "four-sources"
if args.wave_source:
    prefix = "five-sources"
if args.high_waves:
    prefix = "eight-sources"
images, labels = [], []
controller = 'standing-controller-50hz-d450-world-arms2x'
test = standing/'held-out-raises/raise-right'/controller
for side in ('raise-left','raise-right'):
    low = standing/side/'standing-controller'
    high = standing/('held-out-raises/raise-left' if side=='raise-left' else side)/controller
    for video, trial in [(root/f'site/6/{side}-synchronized.mp4',low),(high/'paired.mp4', high)]:
        assert source_id(trial.parent)!=source_id(test.parent)
        for _, x, y in observations(video,trial):
            images.append(x)
            labels.append(y.reshape(-1,8))
if args.extra_performances:
    eval_ids = {source_id(test.parent), source_id(standing/'candidates/raise-left-261125461')}
    for candidate in ('raise-left-261125470','raise-right-261125471'):
        trial = standing/'candidates'/candidate/controller
        assert source_id(trial.parent) not in eval_ids
        for _, x, y in observations(trial/'paired.mp4', trial):
            images.append(x)
            labels.append(y.reshape(-1,8))
if args.wave_source:
    seeds = [261125453]
    if args.high_waves:
        seeds.extend([261125481,261125482,261125483])
    for seed in seeds:
        trial = standing/f'candidates/right-wave-{seed}/standing-controller-50hz-d450'
        assert source_id(trial.parent) != source_id(standing/'candidates/right-wave-261125420')
        for _, x, y in observations(trial/'paired.mp4', trial):
            images.append(x)
            labels.append(y.reshape(-1,8))
extra_dirs = [folder/'training-azimuth'/str(deg) for deg in (-15,-45)]
if both:
    extra_dirs += [folder/'training-azimuth/left'/str(deg) for deg in (-15,-45)]
for d in extra_dirs:
    images.append(features(d/'raise.mp4',0))
    labels.append(np.array(json.loads((d/'labels.json').read_text())['pixels']).reshape(-1,8))
x,y=np.concatenate(images),np.concatenate(labels)
mean,intercept=x.mean(0),y.mean(0)
x-=mean
if len(x) > x.shape[1]:
    gram = x.T @ x
    gram.flat[::len(gram)+1] += 0.01
    coef = np.linalg.solve(gram, x.T @ (y-intercept))
else:
    coef=x.T@np.linalg.solve(x@x.T+0.01*np.eye(len(x)),y-intercept)
np.savez_compressed(folder/f'{prefix}-weights.npz',mean=mean,intercept=intercept,coef=coef)
d=folder/'unseen-azimuth'
results={}
views=list(observations(test/'paired.mp4',test))
views.append(('minus30',features(d/'raise.mp4',0),np.array(json.loads((d/'labels.json').read_text())['pixels'])))
for cam,x,y in views:
    pred=((x-mean)@coef+intercept).reshape(y.shape)
    np.save(folder/f'{prefix}-{cam}-predictions.npy',pred)
    results[cam]=np.linalg.norm(pred-y,axis=-1).mean(0).tolist()
report=dict(train_images=sum(map(len,labels)),joint_indices=joints,mean_error_px=results)
(folder/f'{prefix}-results.json').write_text(json.dumps(report,indent=2)+'\n')
print(report)
