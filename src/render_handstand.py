"""Render the canonical DanceMotion rig in a hand-supported inversion."""

import bpy
import sys
import json
import math
from pathlib import Path
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kinematics import make_dancer
from body_geometry import (
    make_body_geometry,
    floor_alignment,
    floor_clearances,
)

OUT = ROOT / "renders" / "handstand"
DATA = ROOT / "data" / "handstand"

OUT.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)

rig = make_dancer()
geometry = make_body_geometry(rig)

# --------------------------------------------------
# 1. Generate the pose using our own kinematics.
# --------------------------------------------------

def qx(degrees):
    a = math.radians(degrees) / 2
    return (math.cos(a), math.sin(a), 0, 0)

def qy(degrees):
    a = math.radians(degrees) / 2
    return (math.cos(a), 0, math.sin(a), 0)

rotations = {
    "pelvis": qx(180),
    "left_shoulder": qy(135),
    "right_shoulder": qy(-135),
}

positions, orientations = rig.forward(
    rotations=rotations,
    root_position=(0, 0, 1),
)

correction = floor_alignment(positions, geometry)
root_z = 1 + correction[2]

positions, orientations = rig.forward(
    rotations=rotations,
    root_position=(0, 0, root_z),
)

clearances = floor_clearances(positions, geometry)

assert all(v >= -1e-8 for v in clearances.values())
assert abs(clearances["left_palm_pad"]) < 1e-8
assert abs(clearances["right_palm_pad"]) < 1e-8
assert clearances["head_volume"] > 0.20

# --------------------------------------------------
# 2. Set up Blender as a visualization backend.
# --------------------------------------------------

bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)

scene = bpy.context.scene
scene.render.engine = "BLENDER_WORKBENCH"

scene.render.resolution_x = 800
scene.render.resolution_y = 600
scene.render.resolution_percentage = 100

scene.render.pixel_aspect_x = 1
scene.render.pixel_aspect_y = 1

scene.render.image_settings.file_format = "PNG"
scene.display.shading.color_type = "MATERIAL"


def material(name, rgb):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*rgb, 1)
    return mat


blue = material("Body_Blue", (0.12, 0.42, 0.95))
red = material("Head_Red", (0.95, 0.18, 0.18))
orange = material("Pelvis_Orange", (1, 0.45, 0.08))
green = material("Palms_Green", (0.05, 0.90, 0.25))
gray = material("Floor_Gray", (0.30, 0.30, 0.33))


def sphere(name, position, radius, mat):
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=16,
        ring_count=10,
        radius=1,
        location=position,
    )

    obj = bpy.context.object
    obj.name = name
    obj.scale = (radius, radius, radius)
    obj.data.materials.append(mat)
    return obj


def cylinder(name, a, b, radius, mat):
    a, b = Vector(a), Vector(b)
    delta = b - a

    if delta.length < 1e-9:
        return None

    bpy.ops.mesh.primitive_cylinder_add(
        vertices=16,
        radius=1,
        depth=1,
    )

    obj = bpy.context.object
    obj.name = name
    obj.location = (a + b) / 2

    obj.rotation_euler = delta.to_track_quat(
        "Z", "Y"
    ).to_euler()

    obj.scale = (radius, radius, delta.length)
    obj.data.materials.append(mat)

    return obj


# --------------------------------------------------
# 3. Construct visible collision volumes.
# --------------------------------------------------

for capsule in geometry:
    if "palm_pad" in capsule.name:
        mat = green
    elif "head_volume" in capsule.name:
        mat = red
    elif "pelvis_volume" in capsule.name:
        mat = orange
    else:
        mat = blue

    a = positions[capsule.start]
    b = positions[capsule.end]

    sphere(
        capsule.name + "_start",
        a,
        capsule.radius,
        mat,
    )

    if capsule.start != capsule.end:
        sphere(
            capsule.name + "_end",
            b,
            capsule.radius,
            mat,
        )

        cylinder(
            capsule.name + "_body",
            a,
            b,
            capsule.radius,
            mat,
        )


# Floor: upper surface exactly at Z = 0.
bpy.ops.mesh.primitive_cube_add(
    size=1,
    location=(0, 0, -0.04),
)

floor = bpy.context.object
floor.name = "Ground"
floor.scale = (6, 6, 0.08)
floor.data.materials.append(gray)


# --------------------------------------------------
# 4. Three virtual cameras.
# --------------------------------------------------

def camera(name, location):
    bpy.ops.object.camera_add(location=location)

    cam = bpy.context.object
    cam.name = name

    target = Vector((0, 0, 1.25))
    direction = target - cam.location

    cam.rotation_euler = direction.to_track_quat(
        "-Z", "Y"
    ).to_euler()

    cam.data.type = "ORTHO"
    cam.data.ortho_scale = 3.8

    return cam


cameras = {
    "front": camera("Front", (0, 5, 2.4)),
    "side": camera("Side", (5, 0, 2.4)),
    "diagonal": camera("Diagonal", (3.5, 3.5, 2.5)),
}

bpy.context.view_layer.update()

camera_records = {}

for name, cam in cameras.items():
    scene.camera = cam

    scene.render.filepath = str(
        OUT / f"{name}.png"
    )

    bpy.ops.render.render(write_still=True)

    projected = {}

    for joint, point in positions.items():
        uv = world_to_camera_view(
            scene,
            cam,
            Vector(point),
        )

        projected[joint] = [
            uv.x * 800,
            (1 - uv.y) * 600,
        ]

    camera_records[name] = {
        "projection": "orthographic",
        "resolution": [800, 600],
        "ortho_scale": cam.data.ortho_scale,
        "matrix_world": [
            list(row) for row in cam.matrix_world
        ],
        "joints_pixels": projected,
    }


# --------------------------------------------------
# 5. Export exact simulation state.
# --------------------------------------------------

record = {
    "pose_name": "palm_supported_inversion",
    "root_position": [0, 0, root_z],

    "rig": {
        name: {
            "parent": joint.parent,
            "offset": list(joint.offset),
        }
        for name, joint in rig.joints.items()
    },

    "local_rotations": {
        name: list(q)
        for name, q in rotations.items()
    },

    "joints_world": {
        name: list(point)
        for name, point in positions.items()
    },

    "orientations_world": {
        name: list(q)
        for name, q in orientations.items()
    },

    "collision_clearances": clearances,

    "cameras": camera_records,
}

(DATA / "ground_truth.json").write_text(
    json.dumps(record, indent=2)
)

scene.camera = cameras["front"]

scene_file = ROOT / "scenes" / "handstand.blend"

bpy.ops.wm.save_as_mainfile(
    filepath=str(scene_file)
)

print()
print("HANDSTAND_RENDER_SUCCESS")
print("Joints:", len(rig.joints))
print("Collision volumes:", len(geometry))
print("Camera views:", len(cameras))
print("Left palm clearance:", clearances["left_palm_pad"])
print("Right palm clearance:", clearances["right_palm_pad"])
print("Head clearance:", round(clearances["head_volume"], 4))
print("Scene:", scene_file)
print("Images:", OUT)
print("Ground truth:", DATA / "ground_truth.json")
