"""Compare image retrieval with ridge on the same development split and calibration."""
import json
import numpy as np
from benchmark import folder, root, standing, observations
from triangulate import reconstruct


def main():
    images, labels = [], []
    for skill in ('raise-left', 'raise-right'):
        video = root / f'site/6/{skill}-synchronized.mp4'
        for _, x, y in observations(video, standing / skill / 'standing-controller'):
            images.append(x)
            labels.append(y)
    images, labels = np.concatenate(images), np.concatenate(labels)
    trial = standing / 'held-out-raises/raise-right/standing-controller-50hz-d450-world-arms2x'
    predicted, errors = {}, {}
    norms = np.sum(images**2, axis=1)
    for camera, x, y in observations(trial / 'paired.mp4', trial):
        closest = np.argmin(norms - 2 * x @ images.T, axis=1)
        predicted[camera] = labels[closest]
        errors[camera] = np.linalg.norm(predicted[camera] - y, axis=-1).mean(0).tolist()
    calibration = json.loads((trial / 'blender-views/calibration-and-joints.json').read_text())
    xyz = reconstruct(predicted, calibration['views'])
    np.savez_compressed(folder / 'neighbor-predictions.npz', **predicted, xyz_blender_m=xyz)
    with np.load(trial / 'motion.npz') as sim:
        truth = sim['positions_y_up'][:, [16,17,20,21]][:,:,[0,2,1]].copy()
        truth[:,:,1] *= -1
        t = sim['time_s']
    report = dict(per_joint_mean_pixel_error=errors)
    with np.load(folder / 'right-raise-triangulated.npz') as ridge:
        for method, estimate in [('nearest', xyz), ('ridge', ridge['xyz_blender_m'])]:
            height = estimate[:,3,2] - estimate[:,1,2]
            reference = truth[:,3,2] - truth[:,1,2]
            report[method] = dict(wrist_mean_error_m=float(np.linalg.norm(estimate[:,3]-truth[:,3],axis=1).mean()),
                                  peak_height_m=float(height.max()), peak_height_error_m=float(height.max()-reference.max()),
                                  peak_time_error_s=float(t[height.argmax()]-t[reference.argmax()]))
    (folder / 'neighbor-comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)


if __name__ == '__main__':
    main()
