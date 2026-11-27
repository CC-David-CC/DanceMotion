import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kinematics import make_dancer
from contact import make_foot_contacts, contact_positions

rig = make_dancer()
contacts = make_foot_contacts()

def qx(degrees):
    angle = math.radians(degrees) / 2
    return (
        math.cos(angle),
        math.sin(angle),
        0.0,
        0.0,
    )

def analyze(degrees):
    positions, orientations = rig.forward(
        rotations={"pelvis": qx(degrees)},
        root_position=(0, 0, 1),
    )

    points = contact_positions(
        positions, orientations, contacts
    )

    # Include all current joint centers and registered contacts.
    # This is still a sparse geometric approximation.
    candidates = {
        **positions,
        **points,
    }

    lowest_name = min(
        candidates,
        key=lambda name: candidates[name][2]
    )

    lowest_z = candidates[lowest_name][2]

    # Translating the root moves every world-space point equally.
    corrected_root_z = 1.0 - lowest_z

    corrected_positions, corrected_orientations = rig.forward(
        rotations={"pelvis": qx(degrees)},
        root_position=(0, 0, corrected_root_z),
    )

    corrected_contacts = contact_positions(
        corrected_positions,
        corrected_orientations,
        contacts,
    )

    all_corrected = {
        **corrected_positions,
        **corrected_contacts,
    }

    minimum = min(p[2] for p in all_corrected.values())

    assert abs(minimum) < 1e-9
    assert len(corrected_positions) == len(rig.joints)

    print(
        f"{degrees:3d} degrees | "
        f"lowest={lowest_name:16s} | "
        f"root_z={corrected_root_z:7.3f} | "
        f"min_z={minimum:.9f}"
    )

print("Orientation-independent clearance test")
print("-" * 76)

for angle in (0, 45, 90, 135, 180):
    analyze(angle)

print("PASS: Same articulated rig supports all tested orientations.")
print("PASS: Sparse geometry can be aligned above the floor.")
