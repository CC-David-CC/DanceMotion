"""Recover right arm-relative rise from one or two calibrated synthetic camera views."""
import argparse
import json

import numpy as np
from PIL import Image

from benchmark import features, folder, source_id, standing
from body_size_transfer import frame_geometry, first_training_frame, views
from triangulate import reconstruct

joints = [17, 19, 21]
sources = ["raise-left-261125470", "raise-right-261125471", "right-wave-261125453",
           "right-wave-261125481", "right-wave-261125482", "right-wave-261125483"]


def train(training_sources, prefix):
    images, labels, hashes = [], [], []
    for source in training_sources:
        directory = standing / "candidates" / source
        video, = directory.glob("*/paired.mp4")
        hashes.append(source_id(directory))
        calibration = json.loads((video.parent/"blender-views/calibration-and-joints.json").read_text())
        for panel, view in enumerate(views):
            pixels = np.asarray(calibration["views"][view]["pixels"])[:, joints]
            x = features(video, panel)
            assert len(x) == len(pixels)
            images.append(x[::4])
            labels.append(pixels[::4].reshape(-1, 6))
    x, y = np.concatenate(images), np.concatenate(labels)
    mean, intercept = x.mean(0), y.mean(0)
    x -= mean
    coef = x.T @ np.linalg.solve(x @ x.T + .01*np.eye(len(x)), y-intercept)
    np.savez_compressed(folder/f"{prefix}-weights.npz", mean=mean, intercept=intercept, coef=coef,
                        joint_indices=joints, training_source_hashes=hashes)
    return len(x), hashes


def rise(points, up):
    length = np.linalg.norm(np.diff(points, axis=1), axis=-1).sum(axis=1)
    return ((points[:, 2]-points[:, 0]) @ up)/length


def score(estimate, truth):
    return dict(mean_absolute_error=float(np.mean(abs(estimate-truth))),
                peak_error=float(estimate.max()-truth.max()), truth_peak=float(truth.max()),
                estimated_peak=float(estimate.max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--three-sources", action="store_true")
    baseline = parser.parse_args().three_sources
    training_sources = sources[:3] if baseline else sources
    prefix = "arm-size-three-source" if baseline else "arm-size"
    count, hashes = train(training_sources, prefix)
    assert source_id(standing/"raise-right") not in hashes
    report = dict(training_sources=training_sources, training_samples=count, units="fraction of same-side arm length",
                  calibration="Supplied synchronized fixed front and oblique camera matrices",
                  geometry="Black-background synthetic arm; silhouette height and floor anchor from first image",
                  trials={})
    with np.load(folder/f"{prefix}-weights.npz") as archive:
        model = dict(archive)
    for trial in sorted((standing/"raise-right").glob("*-body*-scaled-gains")):
        capture = trial/"blender-views"
        calibration = json.loads((capture/"calibration-and-joints.json").read_text())
        predictions = {}
        indices = np.arange(0,len(calibration["time_s"]),10)
        for panel, view in enumerate(views):
            paths = sorted((capture/"size-test"/view).glob("frame-*.png"))
            np.testing.assert_array_equal([int(p.stem.split("-")[-1])-1 for p in paths],indices)
            images = [Image.open(path).convert("RGB") for path in paths]
            h, origin = frame_geometry(images[0])
            ref_h, ref_origin = frame_geometry(first_training_frame(panel))
            scale = ref_h/h
            shift = ref_origin-origin*scale
            affine = (1/scale,0,-shift[0]/scale,0,1/scale,-shift[1]/scale)
            batch = [np.asarray(im.transform(im.size,Image.Transform.AFFINE,affine,Image.Resampling.BILINEAR)
                                .resize((40,40),Image.Resampling.BOX)).ravel() for im in images]
            output = (np.asarray(batch)/255-model["mean"])@model["coef"]+model["intercept"]
            predictions[view] = (output.reshape(-1,3,2)-shift)/scale
        xyz = reconstruct(predictions,calibration["views"])
        with np.load(trial/"motion.npz") as data:
            truth = rise(data["positions_y_up"][indices][:,joints], [0,1,0])
        estimates = {view:rise(points,[0,-1]) for view,points in predictions.items()}
        estimates["stereo"] = rise(xyz,[0,0,1])
        exact = {v:np.asarray(calibration["views"][v]["pixels"])[indices][:,joints] for v in views}
        oracle = rise(reconstruct(exact,calibration["views"]),[0,0,1])
        np.testing.assert_allclose(oracle,truth,atol=.0001)
        report["trials"][trial.name] = {key:score(value,truth) for key,value in estimates.items()}
        np.savez_compressed(capture/"size-test"/f"{prefix}-predictions.npz",frame_indices=indices,
                            xyz_blender_m=xyz,truth=truth,**estimates,**{v+"_pixels":p for v,p in predictions.items()})
    assert len(report["trials"]) == 2
    (folder/f"{prefix}-benchmark.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    main()
