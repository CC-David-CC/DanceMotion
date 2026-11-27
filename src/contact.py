"""Body-attached contact geometry and floor clearance.

Coordinate convention:
    X right, Y forward, Z up.
    Floor plane: Z = 0.
"""

from dataclasses import dataclass
from kinematics import rotate, add


@dataclass(frozen=True)
class ContactPoint:
    name: str
    joint: str
    offset: tuple


def make_foot_contacts():
    return [
        ContactPoint("left_heel", "left_hindfoot", (0, -0.02, -0.07)),
        ContactPoint("left_forefoot", "left_mtp", (0, 0, -0.045)),
        ContactPoint("right_heel", "right_hindfoot", (0, -0.02, -0.07)),
        ContactPoint("right_forefoot", "right_mtp", (0, 0, -0.045)),
    ]


def contact_positions(positions, orientations, contacts):
    result = {}

    for contact in contacts:
        joint = contact.joint

        result[contact.name] = add(
            positions[joint],
            rotate(orientations[joint], contact.offset)
        )

    return result


def ground_clearance(points, floor_z=0.0):
    return {
        name: position[2] - floor_z
        for name, position in points.items()
    }


def root_translation_for_contact(
    positions,
    orientations,
    contacts,
    target_contact,
    floor_z=0.0,
):
    """Return vertical translation needed to place a contact on floor.

    This is a geometric alignment operation, not a physics solver.
    """
    points = contact_positions(positions, orientations, contacts)

    if target_contact not in points:
        raise ValueError(f"Unknown contact: {target_contact}")

    dz = floor_z - points[target_contact][2]
    return (0.0, 0.0, dz)
