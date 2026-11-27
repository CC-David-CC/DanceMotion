"""Simple capsule-based body geometry.

A capsule is the set of points within `radius` of a
line segment. A zero-length segment represents a sphere.

All dimensions are in meters.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Capsule:
    name: str
    start: str
    end: str
    radius: float

    def __post_init__(self):
        if self.radius <= 0:
            raise ValueError("Capsule radius must be positive")


def make_body_geometry(rig):
    """Generate provisional collision volumes from the rig."""

    capsules = []

    for joint in rig.joints.values():
        if joint.parent is None:
            continue

        capsules.append(
            Capsule(
                name=f"{joint.parent}_to_{joint.name}",
                start=joint.parent,
                end=joint.name,
                radius=(
                    0.016 if joint.name.endswith("_fingertip")
                    else 0.045
                ),
            )
        )

    # Larger volumes around the head and pelvis.
    capsules.extend([
        Capsule("head_volume", "head", "head", 0.105),
        Capsule("pelvis_volume", "pelvis", "pelvis", 0.130),
        Capsule("left_palm_pad", "left_palm", "left_palm", 0.055),
        Capsule("right_palm_pad", "right_palm", "right_palm", 0.055),
    ])

    return tuple(capsules)


def floor_clearances(positions, capsules, floor_z=0.0):
    """Exact clearance of each capsule above a horizontal plane.

    Negative clearance means penetration.
    Zero means geometric contact.
    Positive means separation.
    """

    result = {}

    for capsule in capsules:
        a = positions[capsule.start]
        b = positions[capsule.end]

        result[capsule.name] = (
            min(a[2], b[2])
            - capsule.radius
            - floor_z
        )

    return result


def lowest_surface(positions, capsules, floor_z=0.0):
    clearances = floor_clearances(
        positions, capsules, floor_z
    )

    if not clearances:
        raise ValueError("No collision geometry")

    return min(clearances, key=clearances.get), min(clearances.values())


def floor_alignment(positions, capsules, floor_z=0.0):
    """Vertical translation placing lowest surface on the floor.

    Geometric placement only; this is not a dynamics solver.
    """

    _, clearance = lowest_surface(
        positions, capsules, floor_z
    )

    return (0.0, 0.0, -clearance)
