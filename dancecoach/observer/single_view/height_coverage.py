"""Add a higher realization of the training right raise and repeat the RGB benchmark."""
import json

import numpy as np

from benchmark import folder, root, standing, observations, source_id
from triangulate import reconstruct


def main():
    training = []
    for skill in ('raise-left', 'raise-right'):
        training.append((root/f'site/6/{skill}-synchronized.mp4', standing/skill/'standing-controller'))
    high = standing/'raise-right/standing-controller-50hz-d450-world-arms2x'
    training.append((high/'paired.mp4', high))
    test = standing/'held-out-raises/raise-right/standing-controller-50hz-d450-world-arms2x'
    assert all(source_id(trial.parent) != source_id(test.parent) for _, trial in training)
    images, labels = [], []
    for video, trial in training:
        for _, x, y in observations(video, trial):
            images.append(x)
            labels.append(y.reshape(len(y), 8))
    x, y = np.concatenate(images), np.concatenate(labels)
    mean, intercept = x.mean(0), y.mean(0)
    x -= mean
    coef = x.T @ np.linalg.solve(x @ x.T + 0.01*np.eye(len(x)), y-intercept)
    np.savez_compressed(folder/'high-coverage-weights.npz', mean=mean, intercept=intercept, coef=coef)
    pixels = {cam: ((x-mean) @ coef + intercept).reshape(y.shape)
              for cam, x, y in observations(test/'paired.mp4', test)}
    cal = json.loads((test/'blender-views/calibration-and-joints.json').read_text())
    xyz = reconstruct(pixels, cal['views'])
    np.savez_compressed(folder/'high-coverage-predictions.npz', **pixels, xyz_blender_m=xyz)
    with np.load(test/'motion.npz') as data:
        wrist = data['positions_y_up'][:,21][:,[0,2,1]].copy()
        wrist[:,1] *= -1
        height = xyz[:,3,2]-xyz[:,1,2]
        result = dict(train_images=sum(map(len,labels)), wrist_mean_error_m=float(np.linalg.norm(xyz[:,3]-wrist,axis=1).mean()),
                      peak_height_m=float(height.max()), peak_s=float(data['time_s'][height.argmax()]))
    (folder/'high-coverage-results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__ == '__main__':
    main()
