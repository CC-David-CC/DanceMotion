"""Drive Blender geometry from our independent FK engine."""

import bpy
import json
import math
import sys
from pathlib import Path
from mathutils import Vector

ROOT = Path.home() / "Projects" / "DanceMotion"
sys.path.insert(0, str(ROOT / "src"))

from kinematics import make_dancer

rig = make_dancer()
scene = bpy.context.scene

OUT = ROOT / "data" / "articulated"
OUT.mkdir(parents=True, exist_ok=True)

# Remove any previously generated animation.
for obj in bpy.data.objects:
    if obj.animation_data:
        obj.animation_data_clear()

def qx(angle):
    return (
        math.cos(angle / 2),
        math.sin(angle / 2),
        0,
        0,
    )

def qy(angle):
    return (
        math.cos(angle / 2),
        0,
        math.sin(angle / 2),
        0,
    )

def qz(angle):
    return (
        math.cos(angle / 2),
        0,
        0,
        math.sin(angle / 2),
    )

# Existing cylinder names correspond to FK segments.
links = {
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

def connect(obj, a, b):
    a = Vector(a)
    b = Vector(b)

    delta = b - a
    obj.location = (a + b) / 2
    obj.rotation_euler = delta.to_track_quat("Z", "Y").to_euler()
    obj.scale = (1, 1, delta.length)

frames = []

for frame in range(120):
    scene.frame_set(frame + 1)

    t = frame / 24.0

    rotations = {
        "pelvis": qz(0.15 * math.sin(t)),
        "lumbar": qy(0.12 * math.sin(t * 1.2)),
        "thoracic": qx(0.10 * math.sin(t * 0.8)),

        "left_shoulder": qy(0.7 * math.sin(t * 1.5)),
        "right_shoulder": qy(-0.7 * math.sin(t * 1.5)),

        "left_hip": qx(0.65 * math.sin(t * 1.7)),
        "right_hip": qx(-0.65 * math.sin(t * 1.7)),

        "left_knee": qx(0.35 * (1 + math.sin(t * 1.7))),
        "right_knee": qx(0.35 * (1 - math.sin(t * 1.7))),

        "left_ankle": qx(0.25 * math.sin(t * 1.7)),
        "right_ankle": qx(-0.25 * math.sin(t * 1.7)),
    }

    positions, orientations = rig.forward(
        rotations=rotations,
        root_position=(0, 0, 1),
    )

    for name, position in positions.items():
        obj = bpy.data.objects.get(name)
        if obj is None:
            raise RuntimeError(f"Missing Blender joint: {name}")

        obj.location = position
        obj.keyframe_insert(
            data_path="location",
            frame=frame + 1,
        )

    for name, (parent, child) in links.items():
        obj = bpy.data.objects.get(name)
        if obj is None:
            raise RuntimeError(f"Missing Blender segment: {name}")

        connect(obj, positions[parent], positions[child])

        for property_name in (
            "location",
            "rotation_euler",
            "scale",
        ):
            obj.keyframe_insert(
                data_path=property_name,
                frame=frame + 1,
            )

    frames.append({
        "frame": frame,
        "time_seconds": t,
        "root_position": [0, 0, 1],
        "local_rotations": {
            name: list(q)
            for name, q in rotations.items()
        },
        "joints_world": {
            name: list(position)
            for name, position in positions.items()
        },
    })

scene.frame_start = 1
scene.frame_end = 120
scene.render.fps = 24

(OUT / "motion.json").write_text(
    json.dumps(frames, indent=2)
)

bpy.ops.wm.save_as_mainfile(
    filepath=str(ROOT / "scenes" / "articulated_dancer.blend")
)

print("ARTICULATED_ANIMATION_SUCCESS")
print("Frames:", len(frames))
print("Joints:", len(rig.joints))
print("Scene:", ROOT / "scenes" / "articulated_dancer.blend")
