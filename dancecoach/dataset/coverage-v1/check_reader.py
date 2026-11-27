"""Verify loader time, dancer and camera alignment by projecting each delivered exposure."""
import argparse
import json
from pathlib import Path

import numpy as np

from sequence import Sequences


def check(root, split, people, views, seed, full_resolution, collection="release", skill=None, shard=None):
    reader = Sequences(root, split, seed, people=people, minimum_views=views, collection=collection)
    if shard is not None:
        matches=[(name,group,row) for name,groups in reader.strata.items() for group,rows in groups.items()
                 for row in rows if row["shard"]==shard]
        if len(matches)!=1:
            raise ValueError(f"Expected one indexed capture at {shard}")
        name,group,row=matches[0]
        reader.strata={name:{group:[row]}}
    training = split == "train"
    inputs, targets, take = reader.window(32, nviews=views, transport=training,
                                          sensor=training, full_resolution=full_resolution,skill=skill)
    if skill is not None:
        assert take['skill']==skill
    if shard is not None:
        assert take['shard']==shard
    ticks = inputs["source_tick"]
    valid = inputs["available"]
    receiver = targets["target_tick"][:, None]
    assert (ticks[valid] <= np.broadcast_to(receiver, ticks.shape)[valid]).all()
    if not training:
        np.testing.assert_array_equal(ticks, np.broadcast_to(receiver, ticks.shape))
    if collection in ("dart","dart-refined","dip-balance"):
        packed = root / take["shard"] / "training.npz"
    else:
        release = json.loads((root / "release.json").read_text())
        if people == 1:
            row = next(r for r in release["shards"] if r["shard"] == take["shard"])
        else:
            row = next(r for r in release["multi_person"] if r["scene"] == take["shard"])
        packed = root.parent / row["packed"]
    with np.load(packed) as data:
        room = data["rooms"].tolist().index(take["room"])
        if people == 1:
            world = data["xyz"]
        else:
            world = data["world_m"][room]
            assert data["subjects"].tolist() == take["subjects"]
        np.testing.assert_array_equal(targets["target_world_m"], world[receiver[:, 0]])
        np.testing.assert_array_equal(inputs["source_time_s"][valid], data["time_s"][ticks[valid]])
        points = world[ticks[valid]]
    if collection in ("dart-refined","dip-balance") and people==1:
        part="shoe" if collection=="dip-balance" else "wrist"
        with np.load(packed.parent / take["room"] / (part+"-surfaces.npz")) as labels:
            surface = targets["source_"+part+"_surface"]
            cameras = labels["cameras"].tolist()
            columns = np.array([cameras.index(name) for name in inputs["cameras"]])
            np.testing.assert_array_equal(surface["joints"], labels["joints"])
            np.testing.assert_array_equal(surface["bones"], labels["bones"])
            for name in ("face_index", "local_weight", "skin_weights"):
                np.testing.assert_array_equal(surface[name], labels[name][ticks, columns])
        interval=targets["preceding_physics_interval"]
        end=targets["target_tick"]
        has_interval=end>0
        np.testing.assert_array_equal(interval["available"],has_interval)
        np.testing.assert_array_equal(interval["time_end_s"][has_interval],inputs["receiver_time_s"][has_interval])
        assert np.isnan(interval["shoe_mean_normal_force_N"][~has_interval]).all()
        with np.load(packed.parent/"trajectory.npz") as physical:
            native=physical["load_N"][:,:2].reshape(-1,40,2)
            np.testing.assert_allclose(interval["shoe_mean_normal_force_N"][has_interval],
                                       native[end[has_interval]-1].mean(axis=1),atol=1e-8,rtol=0)
    if collection=="dip-balance" and people==2:
        loads=targets["preceding_physics_interval"]
        np.testing.assert_array_equal(loads["subjects"],take["subjects"])
        end=targets["target_tick"]
        valid_end=end>0
        np.testing.assert_array_equal(loads["available"],valid_end)
        np.testing.assert_array_equal(loads["time_end_s"][valid_end],inputs["receiver_time_s"][valid_end])
        assert np.isnan(loads["shoe_mean_normal_force_N"][~valid_end]).all()
        for i,src in enumerate(json.loads((packed.parent/"sources.json").read_text())):
            path=packed.parent/src["capture_directory"]/"trajectory.npz"
            if not path.exists():
                path=root/"balance-pilot"/src["controller_trial"]/"trajectory.npz"
            with np.load(path) as native:
                measured=native["load_N"][:,:2].reshape(-1,40,2)
                np.testing.assert_allclose(loads["shoe_mean_normal_force_N"][valid_end,i],
                                           measured[end[valid_end]-1].mean(axis=1),atol=1e-8,rtol=0)
    camera = inputs["world_to_camera"][valid]
    translated = np.einsum("kab,k...b->k...a", camera[..., :3], points)
    translation = camera[..., 3].reshape(len(points), *([1] * (points.ndim - 2)), 3)
    projected = np.einsum("kab,k...b->k...a", inputs["K"][valid], translated + translation)
    pixels = projected[..., :2] / projected[..., 2:]
    worst = float(np.abs(pixels - targets["source_joints_px"][valid]).max())
    assert worst < .002
    domain = targets["source_in_frame"][valid] & targets["source_within_clip"][valid]
    np.testing.assert_array_equal(targets["source_first_surface_class"][valid] != 0, domain)
    for c in range(views):
        repeat = (ticks[1:, c] == ticks[:-1, c]) & valid[1:, c]
        np.testing.assert_array_equal(inputs["rgb"][1:, c][repeat], inputs["rgb"][:-1, c][repeat])
    return dict(split=split, people=people, views=views, shard=take["shard"], room=take["room"],
                worst_projection_px=worst, delayed_exposures=int(((ticks < receiver) & valid).sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-resolution", action="store_true")
    parser.add_argument("--skill",help="Check windows for this specific skill")
    parser.add_argument("--capture-inventory",type=Path,help="Check every indexed single-person DiP capture in this inventory")
    parser.add_argument("--people",type=int,choices=(1,2))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--collection", choices=["release","dart","dart-refined","dip-balance"],default="release")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    shards=[None]
    if args.capture_inventory:
        if args.collection!="dip-balance" or args.people==2:
            parser.error('--capture-inventory requires the single-person dip-balance collection')
        shards=[str((Path("balance-pilot")/r["inventory"]).parent) for r in json.loads(args.capture_inventory.read_text())["rows"]]
        if not shards or len(shards)!=len(set(shards)):
            parser.error('Expected distinct captures')
    results = [check(root, split, people, views, 430 + views, args.full_resolution, args.collection,args.skill,shard)
               for split in (("development",) if args.collection!="release" else ("train", "development", "test"))
               for shard in shards
               for people in ((args.people,) if args.people else ((1,) if args.collection in ("dart-refined","dip-balance") else (1,2)))
               for views in ((1, 2, 4, 8) if people == 1 or args.collection in ("dart","dip-balance") else (1, 2, 4))]
    if args.output:
        args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(len(results), "window checks; peak pixel residual", max(r["worst_projection_px"] for r in results))
