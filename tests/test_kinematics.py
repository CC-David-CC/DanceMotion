import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kinematics import Joint, Rig, make_dancer


def close(a, b, tolerance=1e-9):
    return math.dist(a, b) < tolerance


rig = make_dancer()

positions, orientations = rig.forward(root_position=(0, 0, 1))

assert len(positions) == 32
assert close(positions["pelvis"], (0, 0, 1))

# Rotation around X, 90 degrees.
angle = math.pi / 2
qx = (math.cos(angle/2), math.sin(angle/2), 0, 0)

rotated, _ = rig.forward(
    rotations={"left_hip": qx},
    root_position=(0, 0, 1)
)

# The hip itself does not move when its local rotation changes.
assert close(rotated["left_hip"], positions["left_hip"])

# Knee position must change.
assert not close(rotated["left_knee"], positions["left_knee"])

# Bone lengths must remain invariant.
for joint in rig.joints.values():
    if joint.parent is None:
        continue

    before = math.dist(
        positions[joint.parent],
        positions[joint.name]
    )

    after = math.dist(
        rotated[joint.parent],
        rotated[joint.name]
    )

    assert abs(before - after) < 1e-9, joint.name

# Invalid cycles must be rejected.
try:
    Rig([
        Joint("a", "b", (0, 0, 1)),
        Joint("b", "a", (0, 0, 1)),
    ])
except ValueError:
    pass
else:
    raise AssertionError("Cyclic rig was accepted")

print("PASS: 32-joint articulated dancer")
print("PASS: Parent-relative quaternion rotations")
print("PASS: All bone lengths preserved")
print("PASS: Cyclic skeleton rejected")
print("Left knee before:", positions["left_knee"])
print("Left knee after: ", rotated["left_knee"])
