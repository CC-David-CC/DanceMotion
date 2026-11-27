"""Associate two sets of frozen poses using only their pixels and calibrated cameras."""
import numpy as np
from scipy.optimize import linear_sum_assignment

TORSO = ('left_shoulder', 'right_shoulder', 'left_hip', 'right_hip')


def intersect(cameras, pixels):
    equations = [pixel[axis] * camera[2] - camera[axis]
                 for camera, pixel in zip(cameras, pixels) for axis in (0, 1)]
    _, _, vectors = np.linalg.svd(equations)
    point = vectors[-1]
    if abs(point[3]) < 1e-10:
        return None
    world = point / point[3]
    if any(camera[2] @ world <= 0 for camera in cameras):
        return None
    return world[:3]


def associate(left, right, cameras):
    costs = np.full((len(left), len(right)), 1e6)
    for i, first in enumerate(left):
        for j, second in enumerate(right):
            errors = []
            for name in TORSO:
                if name not in first or name not in second:
                    continue
                pixels = [first[name], second[name]]
                world = intersect(cameras, pixels)
                if world is None:
                    continue
                for camera, pixel in zip(cameras, pixels):
                    projected = camera @ np.r_[world, 1.]
                    errors.append(np.linalg.norm(projected[:2] / projected[2] - pixel))
            if len(errors) >= 6 and np.mean(errors) <= 3:
                costs[i, j] = np.mean(errors)
    rows, cols = linear_sum_assignment(costs)
    return [(int(i), int(j)) for i, j in zip(rows, cols) if costs[i, j] < 1e6]
