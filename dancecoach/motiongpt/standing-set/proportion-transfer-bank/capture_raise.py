"""Render the corrected third-rig left raise at 10 Hz from two fixed studio cameras."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

bank = Path(__file__).resolve().parent
sys.path.insert(0, str(bank.parent / "clearance-bank"))
from capture import capture, template
from cesium_skin import SkinGirth

parser = argparse.ArgumentParser()
parser.add_argument("--alternate-orbit", action="store_true")
parser.add_argument("--wider-skin", action="store_true")
parser.add_argument("--fitted-feet", action="store_true", help="Fit the foot surface to the saved MuJoCo ankle and toe poses.")
args = parser.parse_args()

row = next(r for r in json.loads((bank / "scores.json").read_text()) if r["skill"] == "raise-left")
run = next(t for t in row["trials"] if t["corrected"])
assert run["continuous_pass"]
source = bank.parent / run["directory"] / "motion.npz"
layout = "camera-test-rotated" if args.alternate_orbit else "camera-test"
girth = SkinGirth()
if args.wider_skin:
    layout += "-wider"
    girth = SkinGirth(torso=1.30, arm=1.20, leg=1.18)
if args.fitted_feet:
    layout += "-articulated-feet"
folder = bank / layout / "left-raise"
folder.mkdir(parents=True, exist_ok=True)
with np.load(source) as a:
    ticks = np.arange(1, len(a["time_s"]), 5)
shots = [next(s for s in template["shots"] if s["view"] == view).copy() for view in ("front", "orbit")]
if args.alternate_orbit:
    # Rotate the entire oblique camera pose around the vertical world axis.
    angle = np.deg2rad(110)
    inverse_rotation = np.eye(4)
    inverse_rotation[:2,:2] = [[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]]
    shots[1]["world_to_camera_cv"] = (np.array(shots[1]["world_to_camera_cv"]) @ inverse_rotation).tolist()
capture(folder, source, dict(seed=row["seed"], sha256=hashlib.sha256(source.read_bytes()).hexdigest()),
        body_scale=.97, source_ticks=ticks, camera_shots=shots, girth=girth,
        articulated_feet=args.fitted_feet, foot_rig=source.with_name("actuated_model.xml") if args.fitted_feet else None)
shots = json.loads((folder / "capture/scene.json").read_text())["shots"]
mapping = {f"{s['view']}-{s['tick']:04d}.png": dict(clip=folder.name, view=s["view"], tick=s["tick"]) for s in shots}
assert len(mapping) == 2 * len(ticks)
(folder.parent / "images.json").write_text(json.dumps(mapping, indent=2))
