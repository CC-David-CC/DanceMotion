"""Recover Blender world coordinates from synchronized front and oblique pixels."""
import json
from pathlib import Path

import numpy as np

folder = Path(__file__).resolve().parent


def reconstruct(pixels, cameras):
    equations = []
    for name in ('front', 'oblique'):
        camera = cameras[name]
        matrix = np.array(camera['projection']) @ np.array(camera['world_to_camera'])
        uv = pixels[name] / np.asarray(camera['resolution'])
        for axis, coord in enumerate((2 * uv[..., 0] - 1, 1 - 2 * uv[..., 1])):
            equations.append(coord[..., None] * matrix[3] - matrix[axis])
    _, _, vh = np.linalg.svd(np.stack(equations, axis=-2))
    point = vh[..., -1, :]
    return point[..., :3] / point[..., 3:]


def main():
    trial = folder.parents[1] / 'motiongpt/standing-set/held-out-raises/raise-right/standing-controller-50hz-d450-world-arms2x'
    calibration = json.loads((trial / 'blender-views/calibration-and-joints.json').read_text())
    cameras = calibration['views']
    joints = [16, 17, 20, 21]
    with np.load(folder / 'right-raise-predictions.npz') as pixels:
        estimate = reconstruct(pixels, cameras)
    times = np.asarray(calibration['time_s'])
    np.savez_compressed(folder / 'right-raise-triangulated.npz', xyz_blender_m=estimate, time_s=times, joints=joints)
    with np.load(trial / 'motion.npz') as motion:
        np.testing.assert_allclose(times, motion['time_s'])
        truth = motion['positions_y_up'][:, joints][:, :, [0, 2, 1]].copy()
        truth[..., 1] *= -1
    exact = reconstruct({k: np.array(v['pixels'])[:, joints] for k, v in cameras.items()}, cameras)
    oracle_error = np.linalg.norm(exact - truth, axis=2).max()
    assert oracle_error < 0.0001
    error = np.linalg.norm(estimate - truth, axis=2)
    report = dict(frames=len(times), exact_projection_max_error_m=float(oracle_error),
                  joint_mean_error_m=error.mean(0).tolist(), joint_indices=joints)
    for label, pose in [('recovered', estimate), ('simulated', truth)]:
        height = pose[:, 3, 2] - pose[:, 1, 2]
        # Calibrate each track from its own reconstructed 3D shoulders across the clip.
        widths = np.linalg.norm(pose[:, 0] - pose[:, 1], axis=-1)
        width = float(np.median(widths))
        report[label] = dict(peak_wrist_above_shoulder_m=float(height.max()), peak_s=float(times[height.argmax()]),
                             median_shoulder_width_m=width,
                             peak_wrist_above_shoulder_widths=float(height.max()/width) if width > 0 else None)
    (folder / 'triangulation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(report)


if __name__ == '__main__':
    main()
