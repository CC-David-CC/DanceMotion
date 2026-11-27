"""Run with blender -b -P this_file -- path/to/standing-controller."""
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector

folder = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
out = Path(sys.argv[sys.argv.index("--views-output")+1]).resolve() if "--views-output" in sys.argv else folder / "blender-views"
out.mkdir(exist_ok=True)
with np.load(folder / "motion.npz") as data:
    xyz = data["positions_y_up"][:, :, [0, 2, 1]].copy()
    xyz[:, :, 1] *= -1
    times = data["time_s"]

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.frame_end = len(times)
scene.render.fps = round(1 / np.median(np.diff(times)))
assert np.allclose(np.diff(times), 1 / scene.render.fps)
scene.render.resolution_x = scene.render.resolution_y = 320
scene.render.resolution_percentage = 100
scene.render.engine = "BLENDER_WORKBENCH"
scene.display.shading.color_type = "OBJECT"
joints = []
for i in range(xyz.shape[1]):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=0.028)
    joint = bpy.context.object
    joint.name = f"joint_{i:02}"
    joints.append(joint)
    for frame, pos in enumerate(xyz[:, i], 1):
        joint.location = pos
        joint.keyframe_insert(data_path="location", frame=frame)

chains = [(0,1,4,7,10), (0,2,5,8,11), (0,3,6,9,12,15), (9,16,18,20), (9,17,19,21)]
for chain in chains:
    for a, b in zip(chain, chain[1:]):
        bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=0.018, depth=1)
        bone = bpy.context.object
        bone.name = f"segment_{a}_{b}"
        bone.color = (0.9, 0.38, 0.1, 1) if chain[-1] in (11,21) else (0.1, 0.65, 0.6, 1)
        bone.rotation_mode = "QUATERNION"
        for frame, pose in enumerate(xyz, 1):
            delta = Vector(pose[b] - pose[a])
            bone.location = (pose[a] + pose[b]) / 2
            bone.rotation_quaternion = delta.to_track_quat("Z", "Y")
            bone.scale.z = delta.length
            for prop in ("location", "rotation_quaternion", "scale"):
                bone.keyframe_insert(data_path=prop, frame=frame)

metadata = {"time_s": times.tolist(), "pixel_origin": "top left, image edges", "views": {}}
sole_path = folder / "sole-surfaces.npz"
if sole_path.exists():
    with np.load(sole_path) as soles:
        assert np.array_equal(times, soles["time_s"])
        transforms = soles["transforms"]
        shoes = []
        for index, name in enumerate(soles["names"].tolist()):
            vertices = soles[name + "_vertices"]
            mesh = bpy.data.meshes.new(name)
            mesh.from_pydata(vertices.tolist(), [], soles[name + "_faces"].tolist())
            obj = bpy.data.objects.new(name, mesh)
            scene.collection.objects.link(obj)
            obj.rotation_mode = "QUATERNION"
            obj.color = (0.8, 0.52, 0.55, 1)
            for frame, transform in enumerate(transforms[:, index], 1):
                obj.location = transform[:, 3]
                obj.rotation_quaternion = Matrix(transform[:, :3]).to_quaternion()
                obj.keyframe_insert(data_path="location", frame=frame)
                obj.keyframe_insert(data_path="rotation_quaternion", frame=frame)
            shoes.append((obj, vertices))
        max_error = 0.
        for frame, pose in enumerate(transforms, 1):
            scene.frame_set(frame)
            for transform, (obj, vertices) in zip(pose, shoes):
                actual = np.asarray(obj.matrix_world)
                delta = vertices @ (actual[:3,:3] - transform[:,:3]).T + actual[:3,3] - transform[:,3]
                max_error = max(max_error, float(np.linalg.norm(delta, axis=1).max()))
        assert max_error < 1e-5
        metadata["sole_surfaces"] = dict(sections=len(shoes), frames=len(times), max_vertex_error_m=max_error)
cameras = [("front", (0, 4, 1.1)), ("oblique", (3, 3, 1.8))]
if "--low-side" in sys.argv:
    cameras = [cameras[0], ("low-side", (3, 0, 0.3))]
for name, location in cameras:
    bpy.ops.object.camera_add(location=location)
    cam = bpy.context.object
    if "--lens-mm" in sys.argv:
        cam.data.lens = float(sys.argv[sys.argv.index("--lens-mm")+1])
    cam.name = name
    cam.rotation_euler = (Vector((0, 0, 1)) - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam
    bpy.context.view_layer.update()
    projection = cam.calc_matrix_camera(bpy.context.evaluated_depsgraph_get(), x=320, y=320)
    view = cam.matrix_world.inverted()
    pixels = []
    error = 0
    for frame, pose in enumerate(xyz, 1):
        scene.frame_set(frame)
        observed = np.array([world_to_camera_view(scene, cam, j.matrix_world.translation)[:2] for j in joints])
        homogeneous = np.column_stack((pose, np.ones(len(pose)))) @ np.asarray(projection @ view).T
        expected = homogeneous[:, :2] / homogeneous[:, 3:4] * 0.5 + 0.5
        error = max(error, float(abs(observed - expected).max() * 320))
        assert homogeneous[:, 3].min() > 0 and observed.min() >= 0 and observed.max() <= 1
        observed[:, 1] = 1 - observed[:, 1]
        pixels.append((320 * observed).tolist())
    assert error < 0.01
    metadata["views"][name] = dict(world_to_camera=list(map(list, view)), projection=list(map(list, projection)),
                                   resolution=[320,320], max_projection_error_px=error, pixels=pixels)
    scene.frame_set(1)
    bpy.ops.wm.save_as_mainfile(filepath=str(out / f"{name}.blend"))
(out / "calibration-and-joints.json").write_text(json.dumps(metadata))
