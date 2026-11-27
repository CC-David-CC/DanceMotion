"""Verify saved Blender animation, camera motion, image hashes and synchronized labels."""
from itertools import combinations
import hashlib
import json
from pathlib import Path
import sys

import bpy
import numpy as np

folder = Path(sys.argv[-1])
names = ("Fixed", "Moving", "Side", "RearDiagonal") if "--four" in sys.argv else ("Fixed", "Moving")
if "--eight" in sys.argv:
    names = ("Fixed","Moving","Side","RearDiagonal","LowDolly","HighPan","Handheld","WideOrbit")
if "--training-orbits" in sys.argv:
    names = tuple(f"TrainingOrbit{i+1}" for i in range(4))
if "--mixed-rig" in sys.argv:
    names=("WallLow","WallHigh","MobileA","MobileB")
motion_check = folder / "motion-check.json"
metadata = json.loads(motion_check.read_text()) if motion_check.exists() else {}
controller = metadata.get("controller_trial")
reports = {}
pairs = []
with np.load(folder / "motion.npz") as reference:
    performance = hashlib.sha256(reference["positions_y_up"].tobytes()).hexdigest()
with np.load(folder / "geometry.npz") as geo:
    vertices, times, world = geo["vertices"], geo["time_s"], geo["xyz"]
for room in ("studio", "rehearsal"):
    dst = folder / room
    full_rate = (dst / "capture-50hz.json").exists()
    manifest = "capture-50hz.json" if full_rate else "capture.json"
    stride = 1 if full_rate else 2
    rows = json.loads((dst / manifest).read_text())
    bpy.ops.wm.open_mainfile(filepath=str(dst / (room + ".blend")))
    scene = bpy.context.scene
    actor = scene.objects["dancer_001"]
    by_frame = {(r["tick"], r["camera"]):r for r in rows}
    assert len(by_frame) == len(rows) == len(range(0, len(times), stride)) * len(names)
    worst_mesh = 0.
    worst_stereo = 0.
    for tick, expected in enumerate(vertices):
        scene.frame_set(tick + 1)
        obj = actor.evaluated_get(bpy.context.evaluated_depsgraph_get())
        actual = np.empty_like(expected)
        obj.data.vertices.foreach_get("co", actual.ravel())
        worst_mesh = max(worst_mesh, float(abs(actual - expected).max()))
        if tick % stride:
            continue
        for name in names:
            row = by_frame[tick,name]
            assert row["time_s"] == times[tick]
            assert row["sha256"] == hashlib.sha256((dst / row["image"]).read_bytes()).hexdigest()
            cv = np.diag([1,-1,-1,1]) @ np.asarray(scene.objects[name].matrix_world.inverted())
            np.testing.assert_allclose(cv, row["world_to_camera_cv"], atol=2e-5)
        cameras = [by_frame[tick, name] for name in names]
        equations = []
        for camera in cameras:
            projection = np.asarray(camera["K"]) @ np.asarray(camera["world_to_camera_cv"])[:3]
            uv = np.asarray(camera["joints_px"])
            equations.extend([uv[:, i, None] * projection[2] - projection[i] for i in (0, 1)])
        for first, second in combinations(range(len(names)), 2):
            pair = equations[first*2:first*2+2] + equations[second*2:second*2+2]
            _, _, vh = np.linalg.svd(np.stack(pair, axis=1))
            points = vh[:, -1, :3] / vh[:, -1, 3:]
            worst_stereo = max(worst_stereo, float(np.linalg.norm(points - world[tick], axis=1).max()))
        pairs.append(dict(split_group=metadata.get("split_group",performance), source_motion_group=performance, controller_trial=controller, room=room, track="dancer_001",
                          source_tick=tick, time_s=float(times[tick]), geometry="geometry.npz",
                          cameras=[dict(image=room+"/"+r["image"], calibration_record=room+"/"+manifest,
                                        camera=r["camera"], tick=tick) for r in cameras]))
    assert worst_mesh < 2e-5, worst_mesh
    assert worst_stereo < 1e-5, worst_stereo
    for name in names:
        transforms = np.array([r["world_to_camera_cv"] for r in rows if r["camera"] == name])
        shift = np.ptp(np.linalg.inv(transforms)[:,:3,3], axis=0).max()
        if name in ("Fixed", "Side", "RearDiagonal", "HighPan","WallLow","WallHigh"):
            assert shift < 1e-5
            if name == "HighPan":
                if "--sampled-eight" in sys.argv:
                    paths=json.loads((dst/"camera-paths.json").read_text())
                    offset=paths["cameras"][name]["aim_height_offset_m"]
                    phase=2*np.pi*np.arange(len(transforms))*stride/(len(times)-1)
                    target=np.column_stack([.48*np.sin(phase),np.zeros(len(phase)),np.full(len(phase),1.+offset)])
                    center=np.linalg.inv(transforms)[:,:3,3]
                    ray=target-center
                    ray/=np.linalg.norm(ray,axis=1,keepdims=True)
                    np.testing.assert_allclose(transforms[:,2,:3],ray,atol=2e-6)
                    # Check the actual pan angle between the opposite extrema of its aim.
                    angle=np.arccos(np.clip(ray[np.argmax(target[:,0])] @ ray[np.argmin(target[:,0])],-1,1))
                    assert angle > np.deg2rad(4)
                else:
                    assert np.ptp(transforms[:,:3,:3],axis=0).max() > .1
        else:
            assert shift > .4
    reports[room] = dict(camera_names=names, images=len(rows), physics_ticks=len(times), joints_per_image=world.shape[1],
                         max_mesh_coordinate_error_m=worst_mesh,
                         max_stereo_error_m_from_exact_projections=worst_stereo,
                         max_joint_reprojection_px=max(r["max_residual_px"] for r in rows))
(folder / "paired-samples.jsonl").write_text("".join(json.dumps(p) + "\n" for p in pairs))
(folder / "capture-check.json").write_text(json.dumps(reports, indent=2))

if len(names) >= 4:
    subsets = {str(n): list(combinations(names, n)) for n in sorted({len(names), 4, 2, 1},reverse=True)}
    (folder / "view-subsets.json").write_text(json.dumps(subsets, indent=2))
