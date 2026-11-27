"""Reproduce the frozen two-landmark model or refit it on the 37 training shards."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / 'samples'
RELEASE = HERE.parents[1] / 'dancecoach/dataset/coverage-v1/release.json'


def features(rgb):
    grey = rgb.mean(axis=-1, dtype=np.float32) / 255
    coarse = grey.reshape(*grey.shape[:3], 16, 3, 16, 4).mean(axis=(4, 6))
    change = coarse - coarse[:, :1]
    return np.concatenate([coarse.reshape(-1, 256), change.reshape(-1, 256)], axis=1)


def train(rows, destination):
    inputs, targets, groups = [], [], []
    for row in rows:
        if row['split'] != 'train':
            continue
        with np.load(DATA / (row['shard'] + '.npz')) as pack:
            inputs.append(features(pack['rgb']))
            targets.append(pack['joints_rgb_px'][:, :, :, [16, 20], :].reshape(-1, 4))
            groups.append(row['group'])
    x, y = np.concatenate(inputs), np.concatenate(targets)
    mean, bias = x.mean(0), y.mean(0)
    x -= mean
    coef = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ (y - bias))
    np.savez(destination, mean=mean, bias=bias, coef=coef, groups=groups)
    print(f'Trained on {len(groups)} shards and {len(x)} images')


def heights(pack, weights):
    x = features(pack['rgb'][:1])
    times, views = pack['rgb'].shape[1:3]
    xy = ((x - weights['mean']) @ weights['coef'] + weights['bias']).reshape(times, views, 2, 2)
    projections = pack['K_rgb'][0] @ pack['cv'][0]
    results = []
    for points, cameras in zip(xy, projections):
        z = []
        for joint in (0, 1):
            equations = points[:, joint, :, None] * cameras[:, None, 2, :] - cameras[:, :2, :]
            homogeneous = np.linalg.svd(equations.reshape(-1, 4))[2][-1]
            z.append(homogeneous[2] / homogeneous[3])
        results.append(100 * (z[1] - z[0]))
    return np.array(results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, help='Save refitted weights to a new .npz file')
    args = parser.parse_args()
    if args.train:
        if args.train.exists() or args.train.suffix != '.npz':
            parser.error('Choose a new .npz output path')
        train(json.loads(RELEASE.read_text())['shards'], args.train)
    with np.load(args.train or HERE / 'weights.npz') as weights:
        for name in ('raise-left-261127017-baseline', 'held-out-raise-left'):
            with np.load(DATA / (name + '.npz')) as pack:
                assert pack['group'].item() not in weights['groups']
                prediction = heights(pack, weights)
                reference = 100 * (pack['xyz'][:, 20, 2] - pack['xyz'][:, 16, 2])
                print(f'{name}: recovered {prediction.max():.2f} cm, reference {reference.max():.2f} cm')
                if name == 'held-out-raise-left':
                    tolerance = 0.01 if args.train else 1e-6
                    np.testing.assert_allclose(prediction, np.load(HERE / 'b-predicted.npy'), atol=tolerance, rtol=0)
                    print(f'Checked all {len(prediction)} heights against archived inference')
