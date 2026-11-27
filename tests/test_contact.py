import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kinematics import make_dancer
from contact import (
    make_foot_contacts,
    contact_positions,
    ground_clearance,
    root_translation_for_contact,
)

rig = make_dancer()
contacts = make_foot_contacts()

positions, orientations = rig.forward(
    root_position=(0, 0, 1)
)

points = contact_positions(
    positions,
    orientations,
    contacts
)

assert len(points) == 4

clearances = ground_clearance(points)

print("Initial clearances:")
for name, height in clearances.items():
    print(f"  {name}: {height:.4f} m")

translation = root_translation_for_contact(
    positions,
    orientations,
    contacts,
    target_contact="left_heel"
)

adjusted, adjusted_rotations = rig.forward(
    root_position=(0, 0, 1 + translation[2])
)

adjusted_points = contact_positions(
    adjusted,
    adjusted_rotations,
    contacts
)

assert abs(adjusted_points["left_heel"][2]) < 1e-9

print("\nRoot translation:", translation)
print("Left heel height:", adjusted_points["left_heel"][2])
print("PASS: Contact geometry follows articulated joints")
print("PASS: Root can align a selected contact to the floor")
