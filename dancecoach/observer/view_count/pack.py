"""Pack verified simulator images and synchronized camera geometry for the view-count experiment."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from PIL import Image

CAMERAS = ("Fixed", "Moving", "Side", "RearDiagonal")
ROOMS = ("studio", "rehearsal")


def pack(folder, out):
    record = json.loads((folder / "motion-check.json").read_text())
    admission = record.get("admission", {})
    if admission.get("accepted") is not True:
        raise ValueError("Training requires an admitted performance")
    with (folder / "geometry.npz").open("rb") as geometry:
        if admission.get("geometry_sha256") != hashlib.file_digest(geometry, "sha256").hexdigest():
            raise ValueError("Training geometry differs from the admitted performance")
    checks = json.loads((folder / "capture-check.json").read_text())
    with np.load(folder / "motion.npz") as f:
        group = hashlib.sha256(f["positions_y_up"].tobytes()).hexdigest()
    with np.load(folder / "geometry.npz") as f:
        xyz, times = f["xyz"], f["time_s"]
    cameras = tuple(checks[ROOMS[0]]["camera_names"])
    shape = (len(ROOMS), len(times), len(cameras))
    rgb = np.empty((*shape, 48, 64, 3), np.uint8)
    extrinsics = np.empty((*shape, 3, 4))
    intrinsics = np.empty((*shape, 3, 3))
    joints_rgb_px = np.empty((*shape, xyz.shape[1], 2), np.float32)
    for room_id, room in enumerate(ROOMS):
        assert tuple(checks[room]["camera_names"]) == cameras
        assert checks[room]["images"] == len(times)*len(cameras)
        seen = set()
        for row in json.loads((folder / room / "capture-50hz.json").read_text()):
            tick, camera = row["tick"], cameras.index(row["camera"])
            assert row["time_s"] == times[tick] and (tick, camera) not in seen
            seen.add((tick, camera))
            ix = (room_id, tick, camera)
            with Image.open(folder / room / row["image"]) as im:
                assert im.size == (384, 288)
                rgb[ix] = im.convert("RGB").resize((64,48), Image.Resampling.BOX)
            joints_rgb_px[ix] = np.asarray(row["joints_px"])/6
            extrinsics[ix] = np.array(row["world_to_camera_cv"])[:3]
            intrinsics[ix] = row["K"]
        assert len(seen) == len(times)*len(cameras)
    # K uses the retained full-size PNG coordinates. The new fields use
    # the same edge-origin coordinate convention on the packed RGB grid.
    packed_K = np.diag([1/6,1/6,1]) @ intrinsics
    camera_xyz = np.einsum("rtcab,tjb->rtcja",extrinsics[..., :3],xyz)+extrinsics[...,3][...,None,:]
    pixels = np.einsum("rtcab,rtcjb->rtcja",packed_K,camera_xyz)
    np.testing.assert_allclose(pixels[...,:2]/pixels[...,2:],joints_rgb_px,atol=.001,rtol=0)
    np.savez_compressed(out, K_rgb=packed_K,joints_rgb_px=joints_rgb_px, rgb=rgb, K=intrinsics, cv=extrinsics, xyz=xyz, time_s=times,
                        group=group, cameras=cameras, rooms=ROOMS,
                        **{key:record[key] for key in ("split_group","joint_names") if key in record})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    pack(args.folder, args.output)
