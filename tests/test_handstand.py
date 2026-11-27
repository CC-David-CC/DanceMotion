import math
import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from kinematics import make_dancer
from body_geometry import (
    make_body_geometry,
    lowest_surface,
    floor_alignment,
    floor_clearances,
)


def qx(degrees):
    a = math.radians(degrees) / 2
    return (math.cos(a), math.sin(a), 0, 0)


def qy(degrees):
    a = math.radians(degrees) / 2
    return (math.cos(a), 0, math.sin(a), 0)


rig = make_dancer()
geometry = make_body_geometry(rig)

# Same anatomical rig, now inverted.
# Shoulders are rotated to extend both arms overhead
# relative to the anatomical body.

rotations = {
    "pelvis": qx(180),
    "left_shoulder": qy(135),
    "right_shoulder": qy(-135),
}

positions, orientations = rig.forward(
    rotations=rotations,
    root_position=(0, 0, 1),
)

lowest_name, initial_clearance = lowest_surface(
    positions, geometry
)

assert lowest_name in (
    "left_palm_pad",
    "right_palm_pad"
), f"Unexpected support surface: {lowest_name}"

# Position the whole articulated body relative to the floor.

translation = floor_alignment(
    positions, geometry
)

root_z = 1 + translation[2]

positions, orientations = rig.forward(
    rotations=rotations,
    root_position=(0, 0, root_z),
)

clearances = floor_clearances(
    positions, geometry
)

# Both palm surfaces must touch the floor.

for side in ("left", "right"):
    name = f"{side}_palm_pad"
    assert abs(clearances[name]) < 1e-8, (
        name, clearances[name]
    )

# The head must remain clear of the floor.

head_clearance = clearances["head_volume"]

assert head_clearance > 0.20, (
    f"Head too close to floor: {head_clearance}"
)

# No collision volume may penetrate the ground.

assert all(
    clearance >= -1e-8
    for clearance in clearances.values()
)

# Check that the two hands are on opposite sides
# of the dancer's anatomical centerline.

assert positions["left_palm"][0] < 0
assert positions["right_palm"][0] > 0

print("Joints:", len(rig.joints))
print("Collision volumes:", len(geometry))
print("Root height:", round(root_z, 4), "m")

print()
print("Ground clearances:")
print(
    "Left palm:",
    round(clearances["left_palm_pad"], 8)
)
print(
    "Right palm:",
    round(clearances["right_palm_pad"], 8)
)
print(
    "Head:",
    round(head_clearance, 4)
)

print()
print("PASS: Both palms contact the ground")
print("PASS: Head remains clear of the ground")
print("PASS: No modeled collision volume penetrates")
print("PASS: Inversion uses the original anatomical rig")
