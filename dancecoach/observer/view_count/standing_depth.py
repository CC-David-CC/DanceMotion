"""Use RGB ankle observations and a calibrated floor to anchor standing-dancer depth."""
import json
from pathlib import Path
import numpy as np
from score_raises import score

HERE = Path(__file__).resolve().parent
DETECTOR = HERE / "orbit-heatmap"
OUTPUT = HERE / "standing-depth"


def infer(camera_predictions, cv, ankle_height):
    rays = np.concatenate((camera_predictions[..., :2], np.ones_like(camera_predictions[..., 2:])), axis=-1)
    rotation = cv[..., :3]
    rays_world = np.einsum("...ab,...ja->...jb", rotation, rays)
    origin = -np.einsum("...ab,...a->...b", rotation, cv[..., 3])
    ankles = rays_world[..., 7:9, :]
    unit_z = ankles[..., 2] / np.linalg.norm(ankles, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        distances = (ankle_height - origin[..., None, 2]) / ankles[..., 2]
    reliable = np.isfinite(distances) & (distances > 0) & (unit_z < -np.sin(np.deg2rad(5)))
    hits = np.where(reliable[...,None], ankles * distances[...,None], 0)
    midpoint = hits.sum(axis=-2) / np.maximum(reliable.sum(axis=-1, keepdims=True), 1)
    # Intersect each joint ray with the vertical plane through the ankle midpoint,
    # facing the camera. The ankle midpoint is expressed relative to the optical centre.
    normal = midpoint[..., :2]
    denom = np.einsum("...a,...ja->...j", normal, rays_world[..., :2])
    with np.errstate(divide="ignore", invalid="ignore"):
        depth = np.square(normal).sum(axis=-1)[...,None] / denom
    usable = reliable.any(axis=-1)[...,None] & np.isfinite(depth) & (depth > 0)
    result = camera_predictions.copy()
    result[...,2] = np.where(usable, depth, camera_predictions[...,2])
    return result, usable


def main():
    OUTPUT.mkdir(exist_ok=True)
    heights = []
    for name in ("train-left.npz","train-right.npz"):
        with np.load(DETECTOR/name) as f:
            heights.append(f["xyz"][:,7:9,2])
    ankle_height = float(np.median(np.concatenate(heights)))
    report = {"training_ankle_height_m":ankle_height}
    for side,archive in (("left",HERE.parents[1]/"dataset/prompt-studio/left-test-461/eight/packed.npz"),
                         ("right",HERE/"held-out.npz")):
        old = np.load(DETECTOR/f"{side}-camera.npy")
        with np.load(archive) as f:
            cv, names = f["cv"], f["cameras"].tolist()
        result, usable = infer(old, cv, ankle_height)
        assert np.isfinite(result).all()
        np.testing.assert_array_equal(result[...,:2], old[...,:2])
        path = OUTPUT/f"{side}-camera.npy"
        np.save(path,result)
        with np.load(archive) as f:
            wrist = 20 if side=="left" else 21
            true_depth = np.einsum("rtca,ta->rtc",cv[...,2,:3],f["xyz"][:,wrist])+cv[...,2,3]
        err = abs(result[...,wrist,2]-true_depth)*100
        baseline = abs(old[...,wrist,2]-true_depth)*100
        report[side] = {"by_camera":{name:dict(used_plane=float(usable[:,:,i,wrist].mean()),
                            old_depth_mae_cm=float(baseline[:,:,i].mean()),depth_mae_cm=float(err[:,:,i].mean()))
                            for i,name in enumerate(names)}, "subsets":score(archive,path,side)}
    (OUTPUT/"scores.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
