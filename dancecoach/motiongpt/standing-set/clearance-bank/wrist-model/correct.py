"""Fit a shared 2D wrist offset from RGB keypoints using the bank's declared splits."""
import argparse
import json
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
bank = here.parent
reserved = bank / 'reserved-raises'


def read(path):
    return json.loads(path.read_text())


def basis(pose, side):
    other = 'right' if side == 'left' else 'left'
    names = [side+'_wrist', side+'_elbow', side+'_shoulder', other+'_shoulder']
    if any(name not in pose for name in names):
        return None
    wrist, elbow, shoulder, opposite = np.array([pose[name] for name in names])
    return np.stack((wrist-elbow, elbow-shoulder, shoulder-opposite), axis=1)


def fit(weights_prior):
    # One robust 2D residual per wrist, with shrinkage toward the original prediction.
    weights = np.zeros(3)
    for _ in range(20):
        residual = np.linalg.norm(train_x @ weights - train_y, axis=1)
        importance = np.minimum(1., 5 / np.maximum(residual, 1e-8))
        design = (train_x * np.sqrt(importance[:, None, None])).reshape(-1,3)
        response = (train_y * np.sqrt(importance[:, None])).ravel()
        weights = np.linalg.solve(design.T @ design + weights_prior*np.eye(3), design.T @ response)
    return weights


if __name__ == '__main__':
    inventory = [r for r in read(bank/'inventory.json') if not r['duplicate_of']]
    splits = {f"clearance-{r['seed']}": r['split'] for r in inventory}
    samples = {'train': [], 'validation': []}
    parser = argparse.ArgumentParser()
    parser.add_argument('--training-expansion', action='store_true')
    args = parser.parse_args()
    datasets = [bank]
    hashes = [r['native_positions_sha256'] for r in inventory if r['split'] in samples]
    if args.training_expansion:
        expansion = bank/'raise-training-expansion'
        datasets.append(expansion)
        here = here/'expanded'
        here.mkdir(exist_ok=True)
        for clip in read(expansion/'verification.json'):
            name = clip['clip']
            source = read(expansion/name/'capture/scene.json')['source']
            seed = source['seed']
            original = next((r for r in inventory if r['seed']==seed),None)
            if original is not None:
                assert original['split']=='train'
            else:
                hashes.append(source['sha256'])
            splits[name]='train'
    for dataset in datasets:
        bank_poses = read(dataset/'vitpose-predictions.json')['rows']
        for key, frame in read(dataset/'images.json').items():
            clip = frame['clip']
            split = splits.get(clip)
            if split not in samples or len(bank_poses[key]) != 1:
                continue
            pose = bank_poses[key][0]
            targets = np.load(dataset/clip/'capture'/(frame['view']+'-targets.npy'))[frame['tick'],0]
            for i, side in enumerate(('left','right')):
                x = basis(pose, side)
                if x is not None:
                    samples[split].append((x, targets[20+i]-pose[side+'_wrist']))
    train_x, train_y = map(np.array, zip(*samples['train']))
    val_x, val_y = map(np.array, zip(*samples['validation']))
    candidates = [np.zeros(3)] + [fit(p) for p in (100, 1000, 10000)]
    errors = [float(np.median(np.linalg.norm(val_x @ w-val_y,axis=1))) for w in candidates]
    weights = candidates[np.argmin(errors)]
    assert set(hashes).isdisjoint(r['sha256'] for r in read(reserved/'results.json'))
    np.savez(here/'weights.npz', weights=weights, development_hashes=hashes)
    report = dict(splits=splits, samples={s:len(v) for s,v in samples.items()},
                  validation_median_px=errors, weights=weights.tolist())
    (here/'fit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)
    for rig, folder in [('rotated', reserved), ('original', reserved/'original-rig')]:
        predictions = read(folder/'vitpose-predictions.json')
        for people in predictions['rows'].values():
            for pose in people:
                for side in ('left','right'):
                    x = basis(pose, side)
                    if x is not None:
                        name = side+'_wrist'
                        pose[name] = (pose[name] + x @ weights).tolist()
        (here/(rig+'.json')).write_text(json.dumps(predictions)+'\n')
