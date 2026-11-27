import math
import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from kinematics import make_dancer
from contact import make_foot_contacts, contact_positions
from body_geometry import (
    make_body_geometry,
    floor_alignment,
    floor_clearances,
)

def qx(degrees):
    a = math.radians(degrees) / 2
    return (math.cos(a), math.sin(a), 0, 0)

def same(a, b):
    return math.dist(a, b) < 1e-9

rig = make_dancer()
assert len(rig.joints) == 32

neutral, orientations = rig.forward(
    root_position=(0, 0, 1)
)

# Verify anatomical hierarchy.
for side in ("left", "right"):
    expected = {
        "hindfoot": "ankle",
        "midfoot": "hindfoot",
        "forefoot": "midfoot",
        "mtp": "forefoot",
        "toe": "mtp",
    }

    for child, parent in expected.items():
        joint = rig.joints[f"{side}_{child}"]
        assert joint.parent == f"{side}_{parent}"

    assert (
        neutral[f"{side}_toe"][1]
        > neutral[f"{side}_ankle"][1]
    )

print("PASS: Both feet have independent articulated chains")

# -------------------------------------------------
# Test 1: Rotate the MTP joint without moving
# the ankle, hindfoot, midfoot or forefoot.
# -------------------------------------------------

bent, _ = rig.forward(
    rotations={"left_mtp": qx(35)},
    root_position=(0, 0, 1),
)

for joint in ("ankle", "hindfoot", "midfoot", "forefoot", "mtp"):
    name = f"left_{joint}"
    assert same(neutral[name], bent[name]), name

assert not same(
    neutral["left_toe"],
    bent["left_toe"]
)

# The other foot must remain unaffected.
assert same(
    neutral["right_toe"],
    bent["right_toe"]
)

print("PASS: Toe articulation is independent")

# -------------------------------------------------
# Test 2: Ankle plantarflexion moves the whole
# distal foot without moving the knee.
# -------------------------------------------------

pointed, _ = rig.forward(
    rotations={"left_ankle": qx(-40)},
    root_position=(0, 0, 1),
)

assert same(
    neutral["left_knee"],
    pointed["left_knee"]
)

assert same(
    neutral["left_ankle"],
    pointed["left_ankle"]
)

assert (
    pointed["left_toe"][2]
    < neutral["left_toe"][2] - 0.05
)

print("PASS: Ankle motion independently articulates the foot")

# -------------------------------------------------
# Test 3: Bone lengths stay fixed.
# -------------------------------------------------

for joint in rig.joints.values():
    if joint.parent is None:
        continue

    original = math.dist(
        neutral[joint.parent],
        neutral[joint.name]
    )

    modified = math.dist(
        pointed[joint.parent],
        pointed[joint.name]
    )

    assert abs(original - modified) < 1e-9

print("PASS: All bone lengths preserved")

# -------------------------------------------------
# Test 4: Neutral foot has level heel/forefoot
# contact patches and no modeled penetration.
# -------------------------------------------------

contacts = make_foot_contacts()
geometry = make_body_geometry(rig)

translation = floor_alignment(neutral, geometry)

aligned, aligned_orientations = rig.forward(
    root_position=(0, 0, 1 + translation[2])
)

points = contact_positions(
    aligned,
    aligned_orientations,
    contacts
)

for side in ("left", "right"):
    heel = points[f"{side}_heel"]
    forefoot = points[f"{side}_forefoot"]

    assert abs(heel[2]) < 1e-9
    assert abs(forefoot[2]) < 1e-9

clearances = floor_clearances(aligned, geometry)

assert min(clearances.values()) >= -1e-9

print("PASS: Neutral feet contact the floor")
print("PASS: No collision volume penetrates")

print()
print("ARTICULATED_FOOT_TEST_SUCCESS")
print("Joints:", len(rig.joints))
print("Collision volumes:", len(geometry))
print("Left toe movement:",
      round(math.dist(neutral["left_toe"], bent["left_toe"]), 4),
      "meters")
