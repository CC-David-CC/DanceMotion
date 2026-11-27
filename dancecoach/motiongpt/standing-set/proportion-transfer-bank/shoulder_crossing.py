"""Predict image-relative wrist elevation, or evaluate frozen predictions against world height."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

bank = Path(__file__).resolve().parent
layouts = ["camera-test", "camera-test-wider", "camera-test-rotated"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def classify(poses, side=0):
    if len(poses) != 1:
        return None
    pose = poses[0]
    indices = [5+side, 9+side, 11+side]
    if min(pose["scores"][index] for index in indices) < .2:
        return None
    shoulder, wrist, hip = np.array(pose["points"])[indices]
    length = np.linalg.norm(shoulder - hip)
    gap = shoulder[1] - wrist[1]
    if length <= 0 or abs(gap) <= .05 * length:
        return None
    return bool(gap > 0)


def predict(folder):
    path = folder / "vitpose-native.json"
    views = {}
    for row in json.loads(path.read_text())["rows"]:
        view, frame = Path(row["case"]).stem.split("-")
        entry = views.setdefault(int(frame), {})
        assert view in ("front", "orbit") and view not in entry
        entry[view] = classify(row["poses"])
    for entry in views.values():
        entry["agreement"] = entry["front"] if entry["front"] == entry["orbit"] else None
    record = dict(input_sha256=digest(path), method="Image y-up wrist minus shoulder with 5% projected same-side shoulder-to-hip deadband and >=0.2 confidence on all three joints.", frames=views)
    (folder / "image-elevation.json").write_text(json.dumps(record, indent=2)+"\n")


def evaluate(folder, capture_folder=None):
    capture_folder = folder if capture_folder is None else capture_folder
    path = folder / "image-elevation.json"
    data = json.loads(path.read_text())
    assert data["input_sha256"] == digest(folder / "vitpose-native.json")
    with np.load(capture_folder / "left-raise/capture/mesh.npz") as mesh:
        xyz = mesh["xyz"][:, 0]
    truth = xyz[:,20,2] > xyz[:,16,2]
    assert {int(i) for i in data["frames"]} == set(range(len(truth)))
    result = {}
    for view in ("front","orbit","agreement"):
        counts = {}
        for raised, label in [(True,"above"),(False,"at_or_below")]:
            answers = [data["frames"][str(i)][view] for i in np.flatnonzero(truth == raised)]
            counts[label] = dict(total=len(answers),correct=answers.count(raised),
                                 wrong=answers.count(not raised),abstained=answers.count(None))
        result[view] = counts
    projection = {}
    for view in ("front", "orbit"):
        pixels = np.load(capture_folder / f"left-raise/capture/{view}-targets.npy")[:,0]
        image_above = pixels[:,20,1] < pixels[:,16,1]
        projection[view] = int(np.count_nonzero(image_above & truth))
    return dict(prediction_sha256=digest(path), counts=result, above_in_true_projection_on_raised_frames=projection)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["predict","evaluate"])
    args = parser.parse_args()
    if args.stage == "predict":
        for layout in layouts:
            predict(bank/layout)
    else:
        rows = {layout:evaluate(bank/layout) for layout in layouts}
        (bank/"image-elevation-results.json").write_text(json.dumps(rows,indent=2)+"\n")
        for layout,result in rows.items():
            print(layout,result["counts"])
