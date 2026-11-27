"""Infer candidate stationary ankle/toe intervals from MotionGPT features and rig motion."""
import numpy as np

# MotionGPT HumanML process_file packs feet_l followed by feet_r.
FOOT_POINTS = [7, 10, 8, 11]


def contact_targets(features, path, rest):
    score = features.reshape(-1, 263)[:, -4:]
    assert len(score) == len(path)
    feet = path[:, FOOT_POINTS]
    anchors = np.full(feet.shape, np.nan)
    low = feet[:, :, 2].min(axis=0)
    for j, body in enumerate(FOOT_POINTS):
        start = None
        for t, point in enumerate(feet[:, j]):
            # Decoder outputs are continuous. A positive feature is evidence of
            # low speed in the source encoding; it does not measure ground force.
            quiet = score[t, j] >= .5 and point[2] <= low[j] + .03
            if start is not None and (not quiet or np.linalg.norm(point-feet[start,j]) > .02):
                if t-start >= 3:
                    anchors[start:t,j] = feet[start:t,j].mean(axis=0)
                    anchors[start:t,j,2] = rest[body,2]
                start = None
            if quiet and start is None:
                start = t
        if start is not None and len(feet)-start >= 3:
            anchors[start:,j] = feet[start:,j].mean(axis=0)
            anchors[start:,j,2] = rest[body,2]
    return anchors
