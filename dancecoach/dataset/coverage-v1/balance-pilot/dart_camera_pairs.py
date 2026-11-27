"""Compare camera-only variations of the exact same physical performance."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def bounds(values):
    return [float(values.min()), float(values.max())]


def room_report(folder, room, packed, index):
    with np.load(folder / room / "joint-view-labels.npz") as labels:
        np.testing.assert_array_equal(labels["time_s"], packed["time_s"])
        np.testing.assert_array_equal(labels["cameras"], packed["cameras"])
        hits = labels["first_surface_class"]
    clear = (hits == 1) | (hits == 2)
    names = packed["cameras"].tolist()
    extrinsic = packed["cv"][index]
    centers = -np.einsum("tcij,tci->tcj", extrinsic[..., :3], extrinsic[..., 3])
    distance = np.linalg.norm(centers - packed["xyz"][:, :1], axis=-1)
    k = packed["K_rgb"][index]
    height = packed["rgb"].shape[-3]
    fov = np.degrees(2 * np.arctan(height / (2 * k[..., 1, 1])))
    by_camera = {}
    for j, name in enumerate(names):
        by_camera[name] = dict(height_m=bounds(centers[:, j, 2]), distance_to_pelvis_m=bounds(distance[:, j]),
                               vertical_fov_deg=bounds(fov[:, j]), clear=int(clear[:, j].sum()),
                               outside=int((hits[:, j] == 0).sum()), environment=int((hits[:, j] == 4).sum()))
    pairs = []
    for a, b in combinations(range(len(names)), 2):
        left, right = clear[:, a], clear[:, b]
        pairs.append(dict(cameras=[names[a], names[b]], either=int((left | right).sum()),
                          only_first=int((left & ~right).sum()), only_second=int((right & ~left).sum())))
    return dict(landmark_times=int(clear[:, 0].size), any_camera=int(clear.any(axis=1).sum()),
                environment=int((hits == 4).sum()), outside=int((hits == 0).sum()), cameras=by_camera, pairs=pairs)


def main():
    pairs = []
    for file in sorted(HERE.glob("*/capture-eight-*/camera-layout.json")):
        variable = file.parent
        if json.loads(file.read_text())["layout"] != "sampled-eight" or not (variable / "inventory.json").exists():
            continue
        record = json.loads((variable / "inventory.json").read_text())
        matched = []
        for inv in variable.parent.glob("capture-eight-*/inventory.json"):
            layout = inv.parent / "camera-layout.json"
            if layout.exists() and json.loads(layout.read_text())["layout"] != "8":
                continue
            if json.loads(inv.read_text())["controller_trial"] == record["controller_trial"]:
                matched.append(inv.parent)
        for standard in sorted(matched):
            comparison = {}
            with np.load(standard / "training.npz") as a, np.load(variable / "training.npz") as b:
                for name in ("xyz", "time_s", "split_group", "joint_names", "cameras", "rooms"):
                    np.testing.assert_array_equal(a[name], b[name])
                if np.array_equal(a["cv"], b["cv"]) or np.array_equal(a["K"], b["K"]):
                    raise ValueError("Expected different extrinsics and intrinsics")
                for folder, packed in ((standard, a), (variable, b)):
                    comparison[str(folder.relative_to(HERE))] = {
                        room: room_report(folder, room, packed, i) for i, room in enumerate(packed["rooms"].tolist())
                    }
            pairs.append(dict(trial=record["controller_trial"], layouts=comparison))
    out = dict(measure="A clear ray reaches the target or first hits the same dancer. Self-occlusion can remain.",
               paired_performances=len(pairs), comparisons=pairs)
    (HERE / "dart-camera-pairs.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
