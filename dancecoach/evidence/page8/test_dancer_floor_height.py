"""Plane sweep on synchronous studio views using gravity and relative calibration."""
import json
import subprocess
from pathlib import Path

import numpy as np
from floor_palette import bottom_palette

HERE = Path(__file__).resolve().parent
CAPTURES = HERE.parent / "page10/gap-wrist/angle/orbit"
HEIGHTS = np.arange(0.20, 2.001, 0.02)


def calibration(capture, tick):
    views = json.loads((capture / "cameras.json").read_text())["views"]
    poses, focals = [], []
    for name in ("front", "oblique"):
        view = views[name]
        matrix = np.asarray(view["world_to_camera"])
        poses.append(np.linalg.inv(matrix[tick] if matrix.ndim == 3 else matrix))
        focals.append(160 * np.diag(view["projection"])[:2])
    return poses, focals


def rgb(capture, view, tick):
    path = capture / "room/rgb" / view / f"frame-{tick+1:04}.png"
    data = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path),
                                    "-f", "rawvideo", "-pix_fmt", "bgr24", "-"])
    return np.frombuffer(data, np.uint8).reshape(320, 320, 3)


def estimate(front, oblique, rotations, baseline, focals):
    # Each cell votes separately so a single well-aligned texture patch cannot dominate.
    y, x = np.mgrid[192:318:4, 2:318:4]
    selected = bottom_palette(front)[y, x].astype(bool)
    y, x = y[selected], x[selected]
    rays = np.stack([(x-159.5)/focals[0][0], (159.5-y)/focals[0][1], -np.ones(len(x))], axis=1)
    rays = rays @ rotations[0].T
    cells = (y-192)//42 * 4 + x//80
    scores = np.full((12, len(HEIGHTS)), np.inf)
    for i, height in enumerate(HEIGHTS):
        points = (-height*rays/rays[:, 2:3] - baseline) @ rotations[1]
        u = np.rint(159.5 - focals[1][0]*points[:, 0]/points[:, 2]).astype(int)
        v = np.rint(159.5 + focals[1][1]*points[:, 1]/points[:, 2]).astype(int)
        valid = (rays[:, 2]<0) & (points[:, 2]<0) & (u>=0) & (u<320) & (v>=0) & (v<320)
        for cell in range(12):
            use = valid & (cells==cell)
            if use.sum() >= max(30, 0.7*(cells==cell).sum()):
                delta = front[y[use], x[use]].astype(float) - oblique[v[use], u[use]]
                scores[cell, i] = np.abs(delta).mean()
    votes = []
    for curve in scores:
        best = curve.argmin()
        alternatives = curve[np.abs(HEIGHTS-HEIGHTS[best])>.1]
        if np.isfinite(alternatives).sum() >= 5 and alternatives.min()-curve[best] >= 1:
            votes.append(round(HEIGHTS[best], 2))
    median = float(np.median(votes)) if votes else None
    accepted = len(votes)>=4 and np.mean(np.abs(np.array(votes)-median)<=.06)>=.75
    return dict(cell_votes_m=votes, height_m=median if accepted else None)


if __name__ == "__main__":
    rows = []
    for take in ("right912small", "wave914small"):
        for tick in (30, 90, 150):
            capture = CAPTURES / take
            poses, focals = calibration(capture, tick)
            decision = estimate(rgb(capture,"front",tick), rgb(capture,"oblique",tick),
                                [p[:3,:3] for p in poses], poses[1][:3,3]-poses[0][:3,3], focals)
            rows.append(dict(take=take,tick=tick,**decision))
    frozen = HERE / "dancer-floor-observations.json"
    frozen.write_text(json.dumps(rows, indent=2)+"\n")
    rows = json.loads(frozen.read_text())
    for row in rows:
        poses, _ = calibration(CAPTURES/row["take"],row["tick"])
        row["reference_m"] = float(poses[0][2,3])
    report = {"inputs":"Synchronous RGB, known relative camera poses in metres, gravity and intrinsics. Two synthetic rooms with a common front camera height.", "rows":rows}
    (HERE.parents[1]/"site/8/dancer-floor-height.json").write_text(json.dumps(report,indent=2)+"\n")
    for r in rows:
        print(r["take"],r["tick"],r["height_m"],r["reference_m"],len(r["cell_votes_m"]))
