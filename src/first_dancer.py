import bpy
import json
import math
from pathlib import Path
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view

ROOT = Path.home() / "Projects" / "DanceMotion"
OUT = ROOT / "data" / "first_dancer"
RENDERS = ROOT / "renders" / "first_dancer"
OUT.mkdir(parents=True, exist_ok=True)
RENDERS.mkdir(parents=True, exist_ok=True)

bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)

scene = bpy.context.scene
scene.render.engine = "BLENDER_WORKBENCH"
scene.render.resolution_x = 640
scene.render.resolution_y = 480
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.film_transparent = False
scene.camera = None

# One consistent coordinate system:
# X = dancer's right
# Y = forward
# Z = upward
# Units = meters

def material(name, color):
    m = bpy.data.materials.new(name)
    m.diffuse_color = (*color, 1.0)
    return m

body_mat = material("body_blue", (0.16, 0.52, 0.95))
joint_mat = material("joints_orange", (1.0, 0.40, 0.08))
floor_mat = material("floor_gray", (0.25, 0.25, 0.25))

def sphere(name, radius, mat):
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=12,
        ring_count=8,
        radius=radius
    )
    obj = bpy.context.object
    obj.name = name
    obj.data.materials.append(mat)
    return obj

def segment(name, radius, mat):
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=12,
        radius=radius,
        depth=1
    )
    obj = bpy.context.object
    obj.name = name
    obj.data.materials.append(mat)
    return obj

def connect(obj, a, b):
    a, b = Vector(a), Vector(b)
    delta = b - a
    obj.location = (a + b) / 2
    obj.rotation_euler = delta.to_track_quat("Z", "Y").to_euler()
    obj.scale = (1, 1, delta.length)

# Anatomical graph.
# This is a skeletal prototype, not a full biomechanical rig.
bones = {
    "lumbar_1": ("pelvis", "lumbar"),
    "lumbar_2": ("lumbar", "thoracic"),
    "thoracic_1": ("thoracic", "chest"),
    "cervical": ("chest", "neck"),
    "head_link": ("neck", "head"),

    "left_upper_arm": ("left_shoulder", "left_elbow"),
    "left_forearm": ("left_elbow", "left_wrist"),
    "right_upper_arm": ("right_shoulder", "right_elbow"),
    "right_forearm": ("right_elbow", "right_wrist"),

    "left_thigh": ("left_hip", "left_knee"),
    "left_shin": ("left_knee", "left_ankle"),
    "left_foot": ("left_ankle", "left_toe"),

    "right_thigh": ("right_hip", "right_knee"),
    "right_shin": ("right_knee", "right_ankle"),
    "right_foot": ("right_ankle", "right_toe"),
}

joints = {}
links = {}

for parent, child in bones.values():
    for name in (parent, child):
        if name not in joints:
            joints[name] = sphere(name, 0.047, joint_mat)

for name in bones:
    links[name] = segment(name, 0.025, body_mat)

# Ground plane
bpy.ops.mesh.primitive_plane_add(size=20)
floor = bpy.context.object
floor.name = "ground"
floor.data.materials.append(floor_mat)

# Three calibrated cameras
def camera(name, location, target):
    bpy.ops.object.camera_add(location=location)
    obj = bpy.context.object
    obj.name = name
    direction = Vector(target) - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    obj.data.type = "ORTHO"
    obj.data.ortho_scale = 3.8
    return obj

cameras = {
    "front": camera("front", (0, 5, 2), (0, 0, 1)),
    "side": camera("side", (5, 0, 2), (0, 0, 1)),
    "diagonal": camera("diagonal", (3.5, 3.5, 2.5), (0, 0, 1)),
}

# Deterministic procedural choreography
def pose(frame):
    t = frame / 24.0
    wave = math.sin(t * math.tau)
    step = math.sin(t * math.tau * 2)

    p = {
        "pelvis": (0, 0, 1.00),
        "lumbar": (0.03 * wave, 0, 1.15),
        "thoracic": (0.07 * wave, 0, 1.33),
        "chest": (0.11 * wave, 0, 1.48),
        "neck": (0.13 * wave, 0, 1.62),
        "head": (0.14 * wave, 0, 1.80),
    }

    for side, sign in (("left", -1), ("right", 1)):
        p[f"{side}_shoulder"] = (sign * 0.23, 0, 1.49)

        p[f"{side}_elbow"] = (
            sign * (0.43 + 0.08 * wave),
            0.04,
            1.25 + 0.12 * wave * sign
        )

        p[f"{side}_wrist"] = (
            sign * (0.59 + 0.12 * wave),
            -0.06,
            1.10 + 0.18 * wave * sign
        )

        p[f"{side}_hip"] = (sign * 0.12, 0, 0.98)

        swing = step * sign

        p[f"{side}_knee"] = (
            sign * 0.13,
            0.15 * swing,
            0.56 + 0.08 * max(0, swing)
        )

        p[f"{side}_ankle"] = (
            sign * 0.13,
            0.26 * swing,
            0.10 + 0.08 * max(0, swing)
        )

        p[f"{side}_toe"] = (
            sign * 0.13,
            0.22 + 0.26 * swing,
            0.045 + 0.08 * max(0, swing)
        )

    return p

all_frames = []

for frame in range(24):
    scene.frame_set(frame + 1)
    positions = pose(frame)

    for name, xyz in positions.items():
        joints[name].location = xyz

    for name, (a, b) in bones.items():
        connect(links[name], positions[a], positions[b])

    bpy.context.view_layer.update()

    record = {
        "frame": frame,
        "time_seconds": frame / 24.0,
        "joints_world": {
            k: list(v) for k, v in positions.items()
        },
        "cameras": {},
    }

    for cam_name, cam in cameras.items():
        scene.camera = cam

        projected = {}

        for joint_name, xyz in positions.items():
            uv = world_to_camera_view(
                scene, cam, Vector(xyz)
            )

            projected[joint_name] = [
                uv.x * 640,
                (1 - uv.y) * 480
            ]

        record["cameras"][cam_name] = {
            "joints_pixels": projected
        }

        # Render three views of the first pose.
        if frame == 0:
            scene.render.filepath = str(
                RENDERS / f"{cam_name}.png"
            )
            bpy.ops.render.render(write_still=True)

    all_frames.append(record)

camera_data = {}

for name, cam in cameras.items():
    camera_data[name] = {
        "projection": "orthographic",
        "ortho_scale": cam.data.ortho_scale,
        "matrix_world": [
            list(row) for row in cam.matrix_world
        ],
        "resolution": [640, 480],
    }

(OUT / "motion.json").write_text(
    json.dumps(all_frames, indent=2)
)

(OUT / "cameras.json").write_text(
    json.dumps(camera_data, indent=2)
)

scene.camera = cameras["front"]

bpy.ops.wm.save_as_mainfile(
    filepath=str(ROOT / "scenes" / "first_dancer.blend")
)

print("DANCEMOTION_SUCCESS")
print("Frames:", len(all_frames))
print("Joints:", len(joints))
print("Cameras:", len(cameras))
print("Output:", OUT)
