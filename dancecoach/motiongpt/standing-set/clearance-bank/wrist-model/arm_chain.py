"""Estimate shoulder location and both arm segment vectors from native RGB landmarks."""
import numpy as np

from correct import bank, here, read
from oblique_shoulder import features


def arm_points(person, side):
    return np.asarray(person['points'])[np.array([5, 7, 9]) + int(side == 'right')]


def segments(points):
    return np.vstack([points[0], np.diff(points, axis=0)])


def correct_chain(pose, people, side, weights):
    names = [side + '_' + joint for joint in ('shoulder', 'elbow', 'wrist')]
    if len(people) != 1 or any(name not in pose for name in names):
        return pose
    value = features(people[0], side)
    if value is None:
        return pose
    x, scale = value
    offsets = (scale * (x @ weights[int(side == 'right')])).reshape(3, 2)
    points = arm_points(people[0], side) + offsets.cumsum(axis=0)
    return {**pose, **dict(zip(names, points.tolist()))}


if __name__ == '__main__':
    splits = read(here/'expanded/fit.json')['splits']
    samples = [[], []]
    for folder in (bank, bank/'raise-training-expansion'):
        native = {row['case']: row['poses'] for row in read(folder/'vitpose-native.json')['rows']}
        for key, frame in read(folder/'images.json').items():
            clip = frame['clip']
            if splits.get(clip) != 'train' or len(native[key]) != 1:
                continue
            person = native[key][0]
            targets = np.load(folder/clip/'capture'/(frame['view']+'-targets.npy'))[frame['tick'], 0]
            for i, side in enumerate(('left','right')):
                value = features(person, side)
                if value is None:
                    continue
                x, scale = value
                residual = targets[np.array([16,18,20])+i] - arm_points(person, side)
                samples[i].append((x, segments(residual).ravel()/scale))
    fits = []
    for group in samples:
        x, y = map(np.array, zip(*group))
        weights = np.zeros((x.shape[1], 6))
        for _ in range(20):
            error = np.linalg.norm(x @ weights - y, axis=1)
            influence = np.sqrt(np.minimum(1., .1/np.maximum(error, 1e-8)))
            design = x * influence[:, None]
            weights = np.linalg.solve(design.T @ design + np.eye(x.shape[1]), design.T @ (y * influence[:, None]))
        fits.append(weights)
    np.savez(here/'arm-chain.npz', weights=fits, observations=list(map(len, samples)))
    print('Training observations per side', list(map(len, samples)))
