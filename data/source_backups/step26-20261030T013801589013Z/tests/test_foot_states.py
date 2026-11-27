import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from kinematics import make_dancer
from contact import make_foot_contacts
from body_geometry import make_body_geometry
from foot_states import generate_foot_state


rig = make_dancer()
geometry = make_body_geometry(rig)
contacts = make_foot_contacts()


def make(ankle, mtp, gap=0):
    return generate_foot_state(
        rig,
        geometry,
        contacts,
        ankle_degrees=ankle,
        mtp_degrees=mtp,
        ground_gap=gap,
    )


flat = make(0, 0)
demi = make(-35, 35)
pointed = make(-60, -10, 0.15)


def height(pose, name):
    return pose["contact_points"][name][2]


# 1. Flat: heel and forefoot both contact the floor.
for side in ("left", "right"):
    assert abs(height(flat, f"{side}_heel")) < 1e-8
    assert abs(height(flat, f"{side}_forefoot")) < 1e-8


# 2. Demi-pointe: forefoot contacts, heel is elevated.
for side in ("left", "right"):
    assert abs(height(demi, f"{side}_forefoot")) < 1e-8
    assert height(demi, f"{side}_heel") > 0.08


# 3. Pointed: no modeled body surface touches the floor.
assert abs(pointed["minimum_clearance"] - 0.15) < 1e-8

for side in ("left", "right"):
    ankle = pointed["positions"][f"{side}_ankle"]
    toe = pointed["positions"][f"{side}_toe"]

    # Toe extends substantially below the ankle.
    assert toe[2] < ankle[2] - 0.15


# 4. All configurations share the same anatomical rig.
for pose in (flat, demi, pointed):
    assert len(pose["positions"]) == 32
    assert len(pose["collision_clearances"]) == 35


print("Configuration | Root Z | Heel Z | Forefoot Z")
print("-" * 52)

for name, pose in (
    ("Flat", flat),
    ("Demi-pointe", demi),
    ("Pointed", pointed),
):
    print(
        f"{name:13s} | "
        f"{pose['root_position'][2]:6.3f} | "
        f"{height(pose, 'left_heel'):6.3f} | "
        f"{height(pose, 'left_forefoot'):10.3f}"
    )

print()
print("PASS: Flat-foot contact")
print("PASS: Demi-pointe forefoot support geometry")
print("PASS: Airborne pointed-foot geometry")
print("PASS: Shared 32-joint anatomical representation")
