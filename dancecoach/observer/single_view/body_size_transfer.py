"""Frozen-observer size transfer on two synthetic dancers performing a familiar raise."""
import hashlib
import json
import subprocess

import numpy as np
from PIL import Image

from benchmark import folder, standing
from triangulate import reconstruct

views = ("front", "oblique")
weights = folder / "eight-sources-weights.npz"
reference = standing / "raise-right/standing-controller-50hz-d450-world-arms2x/paired.mp4"


def frame_geometry(image):
    """Estimate standing image height and the floor anchor on a black synthetic backdrop."""
    y, x = np.where(np.asarray(image).max(axis=-1) > 30)
    height = float(np.ptp(y) + 1)
    feet = x[y >= y.max() - height * 0.08]
    return height, np.array([(feet.min() + feet.max()) / 2, y.max()], dtype=float)


def first_training_frame(panel):
    rgb = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(reference), "-vf",
                                   f"crop=320:320:{panel * 320}:0", "-frames:v", "1",
                                   "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
    return Image.frombytes("RGB", (320, 320), rgb)


def predict(images, model, scale, shift):
    # Warp into the training frame, then map estimated landmarks back into camera pixels.
    transform = (1/scale, 0, -shift[0]/scale, 0, 1/scale, -shift[1]/scale)
    features = []
    for image in images:
        warped = image.transform(image.size, Image.Transform.AFFINE, transform, Image.Resampling.BILINEAR)
        features.append(np.asarray(warped.resize((40, 40), Image.Resampling.BOX)).ravel())
    x = np.asarray(features) / 255
    output = (x - model["mean"]) @ model["coef"] + model["intercept"]
    return (output.reshape(-1, 4, 2) - shift) / scale


def main():
    report = {"weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
              "training_frame": str(reference.relative_to(standing)), "sample_rate_hz": 5,
              "scope": "Known motion source, held-out body geometry, fixed cameras, black backdrop.", "trials": {}}
    with np.load(weights) as archive:
        model = dict(archive)
    for trial in sorted((standing / "raise-right").glob("*-body*-scaled-gains")):
        capture = trial / "blender-views"
        output = capture / "size-test"
        pred = {"raw": {}, "normalized": {}}
        frame_ids = None
        transforms = {}
        for panel, view in enumerate(views):
            paths = sorted((output / view).glob("frame-*.png"))
            indices = np.array([int(path.stem.split("-")[-1]) - 1 for path in paths])
            if frame_ids is not None:
                np.testing.assert_array_equal(frame_ids, indices)
            frame_ids = indices
            images = [Image.open(path).convert("RGB") for path in paths]
            ref_height, ref_anchor = frame_geometry(first_training_frame(panel))
            height, anchor = frame_geometry(images[0])
            scale = ref_height / height
            shift = ref_anchor - anchor * scale
            transforms[view] = dict(scale=scale, shift_px=shift.tolist())
            pred["raw"][view] = predict(images, model, 1., np.zeros(2))
            pred["normalized"][view] = predict(images, model, scale, shift)
        predictions = output / "frozen-pixels.npz"
        np.savez_compressed(predictions, frame_indices=frame_ids,
                            **{f"{m}_{v}": points for m, panels in pred.items() for v, points in panels.items()})
        cal = json.loads((capture / "calibration-and-joints.json").read_text())
        np.testing.assert_array_equal(frame_ids, np.arange(0, len(cal["time_s"]), 10))
        with np.load(trial / "motion.npz") as data:
            pose = data["positions_y_up"][frame_ids]
            times = data["time_s"][frame_ids]
        true_height = pose[:, 21, 1] - pose[:, 17, 1]
        wrist = pose[:, 21, [0, 2, 1]].copy()
        wrist[:, 1] *= -1
        row = dict(transforms=transforms, frames=len(times), true_peak_m=float(true_height.max()),
                   true_peak_s=float(times[true_height.argmax()]), pixels_sha256=hashlib.sha256(predictions.read_bytes()).hexdigest())
        for method, panels in pred.items():
            xyz = reconstruct(panels, cal["views"])
            height = xyz[:, 3, 2] - xyz[:, 1, 2]
            row[method] = dict(peak_m=float(height.max()), peak_s=float(times[height.argmax()]),
                               mean_wrist_error_m=float(np.linalg.norm(xyz[:, 3]-wrist, axis=1).mean()),
                               above_shoulder_frame_agreement=float(np.mean((height > 0) == (true_height > 0))))
        report["trials"][trial.name] = row
    (folder / "body-size-transfer.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
