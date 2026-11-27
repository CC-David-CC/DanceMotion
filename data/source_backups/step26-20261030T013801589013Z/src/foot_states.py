"""Procedural articulated-foot configurations.

Uses the canonical DanceMotion rig and collision geometry.
No Blender dependencies.
"""

import math

from contact import contact_positions
from body_geometry import (
    floor_alignment,
    floor_clearances,
)


def qx(degrees):
    half = math.radians(degrees) / 2
    return (
        math.cos(half),
        math.sin(half),
        0.0,
        0.0,
    )


def generate_foot_state(
    rig,
    geometry,
    contacts,
    ankle_degrees,
    mtp_degrees,
    ground_gap=0.0,
):
    """Generate a pose from joint angles and geometric clearance.

    ground_gap:
        Minimum body-surface distance above the floor, in meters.

    This is kinematics, not a dynamics or balance solver.
    """

    if ground_gap < 0:
        raise ValueError("ground_gap must be nonnegative")

    rotations = {}

    for side in ("left", "right"):
        rotations[f"{side}_ankle"] = qx(ankle_degrees)
        rotations[f"{side}_mtp"] = qx(mtp_degrees)

    # Solve the articulated pose at an arbitrary initial height.
    positions, orientations = rig.forward(
        rotations=rotations,
        root_position=(0, 0, 1),
    )

    # Position the entire body relative to the floor.
    dz = floor_alignment(
        positions,
        geometry,
    )[2]

    root_z = 1 + dz + ground_gap

    positions, orientations = rig.forward(
        rotations=rotations,
        root_position=(0, 0, root_z),
    )

    clearances = floor_clearances(
        positions,
        geometry,
    )

    patches = contact_positions(
        positions,
        orientations,
        contacts,
    )

    minimum = min(clearances.values())

    assert abs(minimum - ground_gap) < 1e-8
    assert all(c >= -1e-8 for c in clearances.values())

    return {
        "root_position": (0, 0, root_z),
        "local_rotations": rotations,
        "positions": positions,
        "orientations": orientations,
        "contact_points": patches,
        "collision_clearances": clearances,
        "minimum_clearance": minimum,
    }
