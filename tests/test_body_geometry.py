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
    floor_clearances,
    lowest_surface,
    floor_alignment,
)

rig = make_dancer()
geometry = make_body_geometry(rig)


def qx(degrees):
    half = math.radians(degrees) / 2

    return (
        math.cos(half),
        math.sin(half),
        0,
        0,
    )


print("Capsules:", len(geometry))
print()
print("Angle | Lowest surface          | Root Z | Clearance")
print("-" * 68)

for degrees in (0, 45, 90, 135, 180):
    rotations = {"pelvis": qx(degrees)}

    positions, orientations = rig.forward(
        rotations=rotations,
        root_position=(0, 0, 1),
    )

    name, before = lowest_surface(
        positions, geometry
    )

    translation = floor_alignment(
        positions, geometry
    )

    corrected_root = (
        0,
        0,
        1 + translation[2]
    )

    corrected_positions, _ = rig.forward(
        rotations=rotations,
        root_position=corrected_root,
    )

    clearances = floor_clearances(
        corrected_positions,
        geometry
    )

    minimum = min(clearances.values())

    assert abs(minimum) < 1e-9
    assert all(c >= -1e-9 for c in clearances.values())

    print(
        f"{degrees:5d} | "
        f"{name:23s} | "
        f"{corrected_root[2]:6.3f} | "
        f"{minimum:+.9f}"
    )


# Demonstrate why joint centers alone are insufficient.
positions, _ = rig.forward(
    rotations={"pelvis": qx(180)},
    root_position=(0, 0, 0.8),
)

lowest_joint = min(p[2] for p in positions.values())
name, lowest_body = lowest_surface(positions, geometry)

print()
print("Inverted body:")
print("Lowest joint center:", round(lowest_joint, 4))
print("Lowest body surface:", round(lowest_body, 4))

assert abs(lowest_joint) < 1e-9
assert lowest_body < -0.09

print()
print("PASS: Capsule geometry follows the articulated rig")
print("PASS: Body volume is considered during floor alignment")
print("PASS: All five orientations are geometrically supported")
print("PASS: Joint-only penetration is detected")
