"""Train an independent four-landmark RGB observer and score a disjoint right raise."""
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

folder = Path(__file__).resolve().parent
root = folder.parents[1]
standing = root / 'motiongpt/standing-set'
joints = [16, 17, 20, 21]


def features(video, panel):
    filters = f'crop=320:320:{panel * 320}:0,scale=40:40:flags=area'
    raw = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', str(video), '-vf', filters,
                                   '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-'])
    return np.frombuffer(raw, np.uint8).reshape(-1, 4800).astype(float) / 255


def observations(video, trial):
    labels = json.loads((trial / 'blender-views/calibration-and-joints.json').read_text())
    for panel, camera in enumerate(('front', 'oblique')):
        x = features(video, panel)
        y = np.asarray(labels['views'][camera]['pixels'])[:, joints]
        assert len(x) == len(y)
        yield camera, x, y


def source_id(path):
    with np.load(path / 'motion.npz') as data:
        return hashlib.sha256(data['positions_y_up'].tobytes()).hexdigest()


def main():
    images, targets, train_ids = [], [], []
    for side in ('raise-left', 'raise-right'):
        train_ids.append(source_id(standing / side))
        for _, x, y in observations(root / f'site/6/{side}-synchronized.mp4',
                                     standing / side / 'standing-controller'):
            images.append(x)
            targets.append(y.reshape(len(y), 8))
    x, y = np.concatenate(images), np.concatenate(targets)
    mean, intercept = x.mean(0), y.mean(0)
    x -= mean
    coef = x.T @ np.linalg.solve(x @ x.T + 0.01 * np.eye(len(x)), y - intercept)
    np.savez_compressed(folder / 'weights.npz', coef=coef, mean=mean, intercept=intercept)
    test = standing / 'held-out-raises/raise-right'
    assert source_id(test) not in train_ids
    trial = test / 'standing-controller-50hz-d450-world-arms2x'
    results, predicted = {}, {}
    for camera, x, y in observations(trial / 'paired.mp4', trial):
        estimate = ((x - mean) @ coef + intercept).reshape(y.shape)
        predicted[camera] = estimate
        error = np.linalg.norm(estimate - y, axis=2)
        results[camera] = dict(frames=len(y), mean_px=float(error.mean()),
                               per_joint_mean_px=error.mean(0).tolist(),
                               static_mean_pose_error_px=float(np.linalg.norm(intercept.reshape(4, 2) - y, axis=2).mean()))
    np.savez_compressed(folder / 'right-raise-predictions.npz', **predicted)
    report = dict(train_images=sum(map(len, targets)), train_source_ids=train_ids,
                  test_source_id=source_id(test), joint_indices=joints, panel_size_px=320, results=results)
    (folder / 'benchmark.json').write_text(json.dumps(report, indent=2) + '\n')
    print(report)


if __name__ == '__main__':
    main()
