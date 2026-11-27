"""Fill the interleaved exposures from a saved 50 Hz Blender scene; keep the 25 Hz preview intact."""
from pathlib import Path
import json
import os
import sys

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "DanceMotion-Kimodo-Pilot"))
from render_blender import sha256

folder = Path(sys.argv[-2])
room = sys.argv[-1]
dst = folder / room
scene = bpy.context.scene
with np.load(folder / "geometry.npz") as f:
    xyz, times = f["xyz"], f["time_s"]
preview = json.loads((dst / "capture.json").read_text())
by_frame = {(r["tick"], r["camera"]):r for r in preview}
rows = []
for tick, time in enumerate(times):
    scene.frame_set(tick + 1)
    for name in ("Fixed", "Moving"):
        image = dst / "50hz" / name / f"{tick:04d}.png"
        image.parent.mkdir(exist_ok=True, parents=True)
        if tick % 2 == 0:
            row = by_frame[tick, name].copy()
            previous = dst / row["image"]
            if image.exists():
                assert os.path.samefile(image, previous)
            else:
                os.link(previous, image)
        else:
            cam = scene.objects[name]
            scene.camera = cam
            ref = by_frame[tick - 1, name]
            k = np.array(ref["K"])
            cv = np.diag([1, -1, -1, 1]) @ np.asarray(cam.matrix_world.inverted())
            p = xyz[tick] @ cv[:3, :3].T + cv[:3, 3]
            uvw = p @ k.T
            uv = uvw[:, :2] / uvw[:, 2:]
            ndc = np.array([list(world_to_camera_view(scene, cam, Vector(j))) for j in xyz[tick]])
            native = np.column_stack((scene.render.resolution_x*ndc[:,0], scene.render.resolution_y*(1-ndc[:,1])))
            err = float(np.linalg.norm(uv-native, axis=1).max())
            assert err < .002
            scene.render.filepath = str(image)
            bpy.ops.render.render(write_still=True)
            row = dict(tick=tick, time_s=float(time), camera=name, K=k.tolist(), world_to_camera_cv=cv.tolist(),
                       sha256=sha256(image), joints_px=uv.tolist(), max_residual_px=err)
        row["image"] = str(image.relative_to(dst))
        rows.append(row)
(dst / "capture-50hz.json").write_text(json.dumps(rows))
