"""Measure the wrist selected by the prompt for two held-out unilateral raises."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import numpy as np
from score import fuse


def score(archive, predictions, side):
    wrist = 20 if side == "left" else 21
    shoulder = wrist-4
    with np.load(archive) as f:
        xyz, cv, names = f["xyz"], f["cv"], f["cameras"]
    pred = np.load(predictions)
    assert pred.shape == (*cv.shape[:3],22,3) and np.isfinite(pred).all()
    raised = xyz[:,wrist,2] > xyz[:,shoulder,2]
    if not raised.any():
        raise ValueError("No realized raise in this evaluation take")
    rows = {}
    for count in sorted({1,2,4,len(names)}):
        for views in combinations(range(len(names)),count):
            pose = fuse(pred[:,:,views],cv[:,:,views])
            error = 100*np.linalg.norm(pose[:,:,wrist]-xyz[None,:,wrist],axis=-1)
            heights = pose[:,:,20:22,2]-pose[:,:,16:18,2]
            side_id = wrist-20
            detected = (heights[:,:,side_id]>0) & (heights[:,:,1-side_id]<0)
            rows["+".join(names[list(views)])] = dict(mean_cm=float(error.mean()),
                raised_mean_cm=float(error[:,raised].mean()),p95_cm=float(np.percentile(error,95)),
                raised_correct_side_fraction=float(detected[:,raised].mean()),
                false_raise_fraction=float(detected[:,~raised].mean()),raised_ticks=int(raised.sum()))
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("predictions",type=Path)
    p.add_argument("side",choices=("left","right"))
    p.add_argument("output",type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(score(a.archive,a.predictions,a.side),indent=2)+"\n")
