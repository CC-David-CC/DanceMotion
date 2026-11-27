"""Visualize DanceMotion's capsule geometry in Blender.

The body state comes exclusively from our FK engine.
Blender is only a renderer.
"""

import bpy
import sys
import math
import json
from pathlib import Path
from mathutils import Vector

ROOT = Path.home() / "Projects" / "DanceMotion"
sys.path.insert(0, str(ROOT / "src"))

from kinematics import make_dancer
from body_geometry import (
    make_body_geometry,
    floor_alignment,
    floor_clearances,
    lowest_surface,
)

OUT = ROOT / "renders" / "contact_sweep"
OUT.mkdir(parents=True, exist_ok=True)

rig = make_dancer()
geometry = make_body_geometry(rig)

bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)

scene = bpy.context.scene
scene.render.engine = "BLENDER_WORKBENCH"
scene.render.resolution_x = 800
scene.render.resolution_y = 600
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.display.shading.color_type = "MATERIAL"

scene.render.fps = 24


def material(name, rgb):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*rgb, 1.0)
    return mat


blue = material("body", (0.12, 0.40, 0.95))
orange = material("pelvis", (1.0, 0.40, 0.08))
red = material("head", (0.95, 0.20, 0.20))
green = material("lowest_surface", (0.05, 1.0, 0.20))
gray = material("floor", (0.30, 0.30, 0.32))


def sphere(name, radius, mat):
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=12,
        ring_count=8,
        radius=1,
    )
    obj = bpy.context.object
    obj.name = name
    obj.scale = (radius,) * 3
    obj.data.materials.append(mat)
    return obj


def cylinder(name, radius, mat):
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=12,
        radius=1,
        depth=1,
    )
    obj = bpy.context.object
    obj.name = name
    obj.scale = (radius, radius, 1)
    obj.data.materials.append(mat)
    return obj


def position_segment(obj, a, b, radius):
    a, b = Vector(a), Vector(b)
    delta = b - a

    obj.location = (a + b) / 2
    obj.rotation_euler = delta.to_track_quat(
        "Z", "Y"
    ).to_euler()

    obj.scale = (radius, radius, delta.length)


# Floor: upper surface exactly at Z=0.
bpy.ops.mesh.primitive_cube_add(
    size=1,
    location=(0, 0, -0.04),
)
floor = bpy.context.object
floor.name = "Ground_Z_0"
floor.scale = (6, 6, 0.08)
floor.data.materials.append(gray)


# Create one persistent set of collision objects.
parts = {}

for capsule in geometry:
    if "head" in capsule.name:
        mat = red
    elif "pelvis" in capsule.name:
        mat = orange
    else:
        mat = blue

    a = sphere(capsule.name + "_A", capsule.radius, mat)

    if capsule.start == capsule.end:
        parts[capsule.name] = (a, None, None)
    else:
        b = sphere(capsule.name + "_B", capsule.radius, mat)
        body = cylinder(capsule.name + "_body", capsule.radius, mat)
        parts[capsule.name] = (a, b, body)


marker = sphere("Lowest_surface_marker", 0.055, green)


# Camera
bpy.ops.object.camera_add(
    location=(3.5, 5.0, 2.7)
)
camera = bpy.context.object
camera.name = "Inspection_camera"

target = Vector((0, 0, 0.95))
direction = target - camera.location

camera.rotation_euler = direction.to_track_quat(
    "-Z", "Y"
).to_euler()

camera.data.type = "ORTHO"
camera.data.ortho_scale = 3.5
scene.camera = camera


def qx(degrees):
    angle = math.radians(degrees) / 2
    return (
        math.cos(angle),
        math.sin(angle),
        0.0,
        0.0,
    )


# Upright -> inverted -> upright.
angles = (
    list(range(0, 181, 5))
    + list(range(175, -1, -5))
)

records = []

for index, angle in enumerate(angles):
    frame = index + 1
    scene.frame_set(frame)

    rotations = {"pelvis": qx(angle)}

    # Initial arbitrary root position.
    positions, orientations = rig.forward(
        rotations=rotations,
        root_position=(0, 0, 1),
    )

    # Align the lowest modeled surface with the floor.
    correction = floor_alignment(
        positions, geometry
    )

    root_z = 1 + correction[2]

    positions, orientations = rig.forward(
        rotations=rotations,
        root_position=(0, 0, root_z),
    )

    clearances = floor_clearances(
        positions, geometry
    )

    lowest_name, clearance = lowest_surface(
        positions, geometry
    )

    assert abs(clearance) < 1e-8

    # Update the visible collision geometry.
    for capsule in geometry:
        a = positions[capsule.start]
        b = positions[capsule.end]

        obj_a, obj_b, body = parts[capsule.name]

        obj_a.location = a
        obj_a.keyframe_insert(
            data_path="location", frame=frame
        )

        if obj_b is not None:
            obj_b.location = b
            obj_b.keyframe_insert(
                data_path="location", frame=frame
            )

            position_segment(
                body, a, b, capsule.radius
            )

            for prop in (
                "location",
                "rotation_euler",
                "scale",
            ):
                body.keyframe_insert(
                    data_path=prop, frame=frame
                )

    # Identify the lowest capsule endpoint and its surface.
    lowest = next(
        c for c in geometry
        if c.name == lowest_name
    )

    a = Vector(positions[lowest.start])
    b = Vector(positions[lowest.end])

    endpoint = a if a.z <= b.z else b

    marker.location = (
        endpoint.x,
        endpoint.y,
        endpoint.z - lowest.radius,
    )

    marker.keyframe_insert(
        data_path="location", frame=frame
    )

    records.append({
        "frame": frame,
        "angle_degrees": angle,
        "root_z": root_z,
        "lowest_capsule": lowest_name,
        "minimum_clearance": clearance,
    })

    # Render five representative configurations.
    if index < 37 and angle in (0, 45, 90, 135, 180):
        scene.render.filepath = str(
            OUT / f"orientation_{angle:03d}.png"
        )
        bpy.context.view_layer.update()
        bpy.ops.render.render(write_still=True)


scene.frame_start = 1
scene.frame_end = len(angles)
scene.frame_set(1)

data_file = ROOT / "data" / "contact_sweep.json"
data_file.write_text(json.dumps(records, indent=2))

scene_file = ROOT / "scenes" / "contact_sweep.blend"

bpy.ops.wm.save_as_mainfile(
    filepath=str(scene_file)
)

print("COLLISION_VIEW_SUCCESS")
print("Frames:", len(angles))
print("Collision capsules:", len(geometry))
print("Rendered previews: 5")
print("Scene:", scene_file)
print("Data:", data_file)
