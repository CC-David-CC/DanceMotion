"""Evaluate frozen RGB keypoints in calibrated stereo against the realized left arm."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

bank = Path(__file__).resolve().parent
sys.path.insert(0, str(bank.parents[1] / "ensemble-pilot"))
from triangulation import triangulate

parser = argparse.ArgumentParser()
parser.add_argument("--alternate-orbit", action="store_true")
parser.add_argument("--wider-skin", action="store_true")
args = parser.parse_args()
root = bank / ("camera-test-rotated" if args.alternate_orbit else "camera-test")
if args.wider_skin:
    root = root.with_name(root.name + "-wider")
capture = root / "left-raise/capture"
prediction = json.loads((root / "vitpose-native.json").read_text())
assert prediction["manifest_sha256"] == hashlib.sha256((root / "vitpose-inputs.json").read_bytes()).hexdigest()
poses = {r["case"]: r["poses"] for r in prediction["rows"]}
shots = json.loads((capture / "scene.json").read_text())["shots"]
assert len(poses) == len(shots)
by_tick = {}
for shot in shots:
    by_tick.setdefault(shot["tick"], []).append(shot)

rows = []
with np.load(capture / "mesh.npz") as mesh:
    truth = mesh["xyz"][:, 0]
for tick, pair in sorted(by_tick.items()):
    assert {s["view"] for s in pair} == {"front", "orbit"} and len(pair) == 2
    assert pair[0]["source_tick"] == pair[1]["source_tick"] and pair[0]["time_s"] == pair[1]["time_s"]
    row = dict(time_s=pair[0]["time_s"], source_tick=pair[0]["source_tick"])
    for label, coco_id in [("shoulder", 5), ("wrist", 9)]:
        samples = []
        for s in pair:
            detected = poses[f"{s['view']}-{tick:04d}.png"]
            if len(detected) == 1 and detected[0]["scores"][coco_id] >= .2:
                matrix = np.array(s["K"]) @ np.array(s["world_to_camera_cv"])[:3]
                samples.append((matrix, np.array(detected[0]["points"][coco_id])))
        point = triangulate(samples) if len(samples) == 2 else None
        residuals = []
        if point is not None:
            for matrix, pixel in samples:
                projected = matrix @ np.r_[point, 1]
                residuals.append(float(np.linalg.norm(projected[:2]/projected[2] - pixel)))
        row[label] = dict(xyz_m=None if point is None else point.tolist(), residual_px=residuals,
                          accepted=bool(residuals and max(residuals) <= 3))
    row["true_height_cm"] = float(100*(truth[tick,20,2]-truth[tick,16,2]))
    row["height_cm"] = None
    if row["shoulder"]["accepted"] and row["wrist"]["accepted"]:
        row["height_cm"] = 100*(row["wrist"]["xyz_m"][2]-row["shoulder"]["xyz_m"][2])
    rows.append(row)
valid = [r for r in rows if r["height_cm"] is not None]
errors = np.array([r["height_cm"]-r["true_height_cm"] for r in valid])
result = dict(rule="Both left joints in both views at confidence >=0.2; positive depth and <=3 px reprojection per joint per view.",
              accepted=len(valid), samples=len(rows), mae_cm=float(np.abs(errors).mean()) if valid else None,
              bias_cm=float(errors.mean()) if valid else None, truth_peak=max(rows,key=lambda r:r["true_height_cm"]),
              rows=rows)
(root / "stereo-height.json").write_text(json.dumps(result, indent=2)+'\n')
print({k:v for k,v in result.items() if k != "rows"})

from PIL import Image, ImageDraw
peak_tick = max(by_tick, key=lambda i: rows[i]["true_height_cm"])
panels = []
for s in by_tick[peak_tick]:
    view = s["view"]
    panel = Image.open(capture / view / f"{peak_tick:04d}.png").convert("RGB")
    draw = ImageDraw.Draw(panel)
    matrix = np.array(s["K"]) @ np.array(s["world_to_camera_cv"])[:3]
    detected = poses[f"{view}-{peak_tick:04d}.png"]
    for joint, coco in [(16,5),(20,9)]:
        projected = matrix @ np.r_[truth[peak_tick,joint], 1]
        x, y = projected[:2]/projected[2]
        draw.ellipse((x-6,y-6,x+6,y+6),outline="#00ffff",width=2)
        if detected:
            x, y = detected[0]["points"][coco]
            draw.line((x-5,y,x+5,y),fill="yellow",width=2)
            draw.line((x,y-5,x,y+5),fill="yellow",width=2)
    draw.rectangle((0,0,380,24),fill="#13212e")
    draw.text((5,5),f"{view}   {s['time_s']:.2f} s   cyan: MuJoCo   yellow: ViTPose",fill="white")
    panels.append(panel)
plate = Image.new("RGB", (sum(p.width for p in panels), panels[0].height))
plate.paste(panels[0]); plate.paste(panels[1], (panels[0].width,0))
plate.save(root / "peak-comparison.png")
