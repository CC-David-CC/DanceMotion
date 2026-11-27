"""Reconstruct six marked landmarks and a camera sweep in first-camera OpenCV axes."""
import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares


def detect(path):
    b, g, r = cv2.split(cv2.imread(str(path)).astype(float))
    mask = ((r-g > 35) & (b-g > 35)).astype('uint8')
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    dots = centers[1:][stats[1:, 4] >= 4]
    if len(dots) != 6:
        return None
    dots = dots[np.argsort(dots[:, 0])]
    return np.vstack([column[np.argsort(column[:, 1])] for column in (dots[:3], dots[3:])])


def pose(points, pixels, K):
    ok, rv, t = cv2.solvePnP(points, pixels, K, None)
    if not ok:
        raise ValueError("Camera pose fit failed")
    return np.r_[rv.ravel(), t.ravel()]


def recover(folder, K, width):
    frames, pixels = [], []
    for path in sorted(folder.glob('frame-*.png')):
        dots = detect(path)
        if dots is not None:
            frames.append(int(path.stem.split('-')[-1]))
            pixels.append(dots)
    pixels = np.array(pixels)
    first, last = pixels[[0, -1]]
    essential, _ = cv2.findEssentialMat(first, last, K, threshold=1.)
    _, R, t, _ = cv2.recoverPose(essential, first, last, K)
    hom = cv2.triangulatePoints(K @ np.eye(3, 4), K @ np.c_[R, t], first.T, last.T)
    points = (hom[:3] / hom[3]).T.copy()
    points *= width / np.linalg.norm(points[0] - points[3])
    keys = np.linspace(0, len(frames)-1, 15, dtype=int)
    initial = np.r_[points.ravel(), np.concatenate([pose(points, pixels[i], K) for i in keys[1:]])]

    def residual(params):
        xyz = params[:18].reshape(6, 3)
        cameras = np.vstack([np.zeros(6), params[18:].reshape(-1, 6)])
        errors = []
        for i, cam in zip(keys, cameras):
            projected = cv2.projectPoints(xyz, cam[:3], cam[3:], K, None)[0].reshape(6, 2)
            errors.extend((projected - pixels[i]).ravel())
        errors.append(1000 * (np.linalg.norm(xyz[0]-xyz[3]) - width))
        return errors

    fit = least_squares(residual, initial, max_nfev=100)
    if not fit.success:
        raise ValueError(fit.message)
    xyz = fit.x[:18].reshape(6, 3)
    cams = np.array([pose(xyz, dots, K) for dots in pixels])
    for cam in cams:
        if np.min((xyz @ cv2.Rodrigues(cam[:3])[0].T + cam[3:])[:, 2]) <= 0:
            raise ValueError("Landmarks behind camera")
    return dict(frame=frames, points_first_camera_m=xyz, world_to_camera_rotvec_translation=cams,
                intrinsics=K, marker_span_m=width, pixels=pixels)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('frames', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--intrinsics', nargs=3, type=float, required=True, metavar=('FOCAL', 'CX', 'CY'))
    parser.add_argument('--top-span-m', type=float, required=True)
    args = parser.parse_args()
    f, x, y = args.intrinsics
    K = np.array([[f, 0, x], [0, f, y], [0, 0, 1.]])
    np.savez_compressed(args.output, **recover(args.frames, K, args.top_span_m))
