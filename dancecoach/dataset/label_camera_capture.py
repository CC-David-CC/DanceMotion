"""Label existing camera-bank captures using the exact source Blender animation."""
import hashlib
import json
from pathlib import Path
import sys

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix

scene = bpy.context.scene
camera = scene.camera
source = hashlib.sha256(Path(bpy.data.filepath).read_bytes()).hexdigest()
second = "--second" in sys.argv[sys.argv.index("--")+1:]
prefix = "second_joint_" if second else "joint_"
subject = "simulated-dancer-002" if second else "simulated-dancer-001"
joints = sorted((obj for obj in scene.objects if obj.name.startswith(prefix)), key=lambda obj:obj.name)
assert len(joints) == 22
surfaces = {}
for name in ("floor", "ceiling"):
    bpy.ops.mesh.primitive_plane_add(size=1)
    surfaces[name] = bpy.context.object
    surfaces[name].name = "capture_" + name

for arg in sys.argv[sys.argv.index("--")+1:]:
    if arg == "--second":
        continue
    path = Path(arg)
    record = json.loads(path.read_text())
    assert record["source_blend_sha256"] == source
    design = record["design"]
    for name, plane in surfaces.items():
        plane.dimensions = (design["room_width_m"], design["room_length_m"], 0)
        plane.location.z = design["floor_z_m"] if name == "floor" else design["ceiling_height_m"]
    width,height = design["resolution_px"]
    scene.render.resolution_x,scene.render.resolution_y = width,height
    scene.render.resolution_percentage = 100
    camera.data.sensor_fit = "HORIZONTAL"
    camera.data.sensor_width = design["sensor_width_mm"]
    camera.data.lens = design["focal_length_mm"]
    labels = []
    max_error = 0.
    for sample in record["samples"]:
        assert hashlib.sha256((path.parent/sample["filename"]).read_bytes()).hexdigest() == sample["sha256"]
        scene.frame_set(sample["frame"], subframe=sample.get("subframe", 0.0))
        view = Matrix(sample["world_to_camera"])
        camera.matrix_world = view.inverted()
        bpy.context.view_layer.update()
        projection = Matrix(record["projection"]) @ view
        landmarks = []
        for joint in joints:
            world = joint.matrix_world.translation
            ndc = world_to_camera_view(scene,camera,world)
            pixel = (width*ndc.x,height*(1-ndc.y))
            clip = projection @ world.to_4d()
            expected = (width*(1+clip.x/clip.w)/2,height*(1-clip.y/clip.w)/2)
            max_error = max(max_error, *(abs(a-b) for a,b in zip(pixel,expected)))
            in_frame = ndc.z > 0 and 0 <= pixel[0] < width and 0 <= pixel[1] < height
            surface = None
            owner = None
            distance = None
            status = "outside_frame"
            if in_frame:
                origin = camera.matrix_world.translation
                ray = world - origin
                hit, point, _, _, obj, _ = scene.ray_cast(
                    bpy.context.evaluated_depsgraph_get(), origin, ray.normalized(), distance=ray.length)
                if not hit:
                    raise ValueError(f"No rendered surface on ray to {joint.name}")
                surface = obj.name
                owner = obj.get("subject")
                distance = (point - origin).length
                if surface == joint.name:
                    status = "target_marker"
                elif obj in joints and (obj.matrix_world.translation-world).length < 1e-6:
                    status = "coincident_marker"
                elif owner and owner != subject:
                    status = "cross_person_occluded"
                else:
                    status = "occluded"
            landmarks.append(dict(world_m=list(world), pixel_xy=pixel, depth_m=ndc.z, in_frame=in_frame,
                                  center_ray=status, first_surface=surface, first_surface_subject=owner, first_surface_distance_m=distance))
        labels.append(dict(frame=sample["frame"],video_s=sample["video_s"],image_sha256=sample["sha256"],landmarks=landmarks))
    assert max_error < .01
    result=dict(camera_id=record["camera_id"],subject=subject,capture_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                joint_ids=[j.name for j in joints],coordinates="Blender world XYZ meters, pixels from top-left edge",
                max_projection_discrepancy_px=max_error,samples=labels)
    (path.parent/("second-landmarks.json" if second else "landmarks.json")).write_text(json.dumps(result,indent=2)+"\n")
