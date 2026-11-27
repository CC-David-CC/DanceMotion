import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from kinematics import make_dancer
from contact import make_foot_contacts

rig = make_dancer()

positions, orientations = rig.forward(
    root_position=(0, 0, 1)
)

# +X is anatomical right.
assert positions["left_shoulder"][0] < 0
assert positions["right_shoulder"][0] > 0

assert positions["left_hip"][0] < 0
assert positions["right_hip"][0] > 0

# +Y is anatomical forward.
for side in ("left", "right"):
    ankle = positions[f"{side}_ankle"]
    toe = positions[f"{side}_toe"]

    assert toe[1] > ankle[1], (
        f"{side} foot points backward"
    )

# Heels are behind their ankle origins.
contacts = {
    contact.name: contact
    for contact in make_foot_contacts()
}

for side in ("left", "right"):
    heel = contacts[f"{side}_heel"]
    assert heel.offset[1] < 0

print("PASS: Anatomical left/right orientation")
print("PASS: Feet point forward (+Y)")
print("PASS: Heels extend backward (-Y)")
print("PASS: One consistent anatomical coordinate convention")
