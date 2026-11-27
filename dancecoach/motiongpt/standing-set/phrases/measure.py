"""Measure wrist crossings and floor support over continuous composed performances."""
import argparse
import json
from pathlib import Path

import numpy as np

base = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("folders", nargs="*", type=Path)
args = parser.parse_args()
for folder in args.folders or sorted(base.glob("*/standing-controller")):
    with np.load(folder / "motion.npz") as recording:
        pose = recording["positions_y_up"]
        loads = recording["ground_normal_N_left_right_other"]
        times = recording["time_s"]
        fps = round(1 / np.median(np.diff(times)))
        assert np.allclose(np.diff(times), 1 / fps)
        events = []
        for side, wrist, shoulder in (("left",20,16), ("right",21,17)):
            above = pose[:, wrist, 1] > pose[:, shoulder, 1]
            edges = np.diff(np.r_[0, above, 0])
            for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
                events.append(dict(side=side, video_start_s=start/fps, video_end_s=end/fps))
        events.sort(key=lambda e:e["video_start_s"])
        result = dict(seconds=len(pose)/fps, events=events,
                      minimum_combined_sole_N=float(loads[:,:2].sum(1).min()),
                      peak_nonsole_N=float(loads[:,2].max()))
        (folder/"phrase-check.json").write_text(json.dumps(result, indent=2)+"\n")
        print(folder.parent.name, result)
