"""Dependency-free rigid-body forward kinematics.

Conventions:
    Right-handed world coordinates.
    X = right, Y = forward, Z = up.
    Quaternions are (w, x, y, z).
    Rotations are active and parent-relative.
"""
from dataclasses import dataclass
from math import sqrt


def normalize(q):
    length = sqrt(sum(x*x for x in q))
    if length < 1e-12:
        raise ValueError("Zero-length quaternion")
    return tuple(x / length for x in q)


def multiply(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw*bw - ax*bx - ay*by - az*bz,
        aw*bx + ax*bw + ay*bz - az*by,
        aw*by - ax*bz + ay*bw + az*bx,
        aw*bz + ax*by - ay*bx + az*bw,
    )


def rotate(q, v):
    q = normalize(q)
    p = (0.0, *v)
    inverse = (q[0], -q[1], -q[2], -q[3])
    return multiply(multiply(q, p), inverse)[1:]


def add(a, b):
    return tuple(x+y for x, y in zip(a, b))


IDENTITY = (1.0, 0.0, 0.0, 0.0)


@dataclass(frozen=True)
class Joint:
    name: str
    parent: str | None
    offset: tuple


class Rig:
    def __init__(self, joints):
        self.joints = {j.name: j for j in joints}
        if len(self.joints) != len(joints):
            raise ValueError("Duplicate joints")

        roots = [j for j in joints if j.parent is None]
        if len(roots) != 1:
            raise ValueError("Expected exactly one root")

        self.root = roots[0].name
        self.order = []
        visited = set()
        visiting = set()

        def visit(name):
            if name in visiting:
                raise ValueError("Cycle in rig")
            if name in visited:
                return
            if name not in self.joints:
                raise ValueError(f"Unknown joint: {name}")

            visiting.add(name)
            parent = self.joints[name].parent

            if parent is not None:
                visit(parent)

            visiting.remove(name)
            visited.add(name)
            self.order.append(name)

        for name in self.joints:
            visit(name)

    def forward(self, rotations=None, root_position=(0, 0, 0)):
        rotations = rotations or {}
        unknown = set(rotations) - set(self.joints)
        if unknown:
            raise ValueError(f"Unknown rotations: {unknown}")

        positions = {}
        orientations = {}

        for name in self.order:
            joint = self.joints[name]
            local = normalize(rotations.get(name, IDENTITY))

            if joint.parent is None:
                positions[name] = tuple(root_position)
                orientations[name] = local
            else:
                parent = joint.parent
                positions[name] = add(
                    positions[parent],
                    rotate(orientations[parent], joint.offset)
                )
                orientations[name] = normalize(
                    multiply(orientations[parent], local)
                )

        return positions, orientations


def make_dancer():
    """A small articulated starting rig, dimensions in meters."""
    return Rig([
        Joint("pelvis", None, (0, 0, 0)),
        Joint("lumbar", "pelvis", (0, 0, 0.15)),
        Joint("thoracic", "lumbar", (0, 0, 0.18)),
        Joint("chest", "thoracic", (0, 0, 0.15)),
        Joint("neck", "chest", (0, 0, 0.14)),
        Joint("head", "neck", (0, 0, 0.18)),

        Joint("left_shoulder", "chest", (-0.23, 0, 0.01)),
        Joint("left_elbow", "left_shoulder", (-0.25, 0, -0.24)),
        Joint("left_wrist", "left_elbow", (-0.19, 0, -0.19)),
        Joint("left_palm", "left_wrist", (-0.075, 0, -0.075)),
        Joint("left_fingertip", "left_palm", (0, 0.085, 0)),

        Joint("right_shoulder", "chest", (0.23, 0, 0.01)),
        Joint("right_elbow", "right_shoulder", (0.25, 0, -0.24)),
        Joint("right_wrist", "right_elbow", (0.19, 0, -0.19)),
        Joint("right_palm", "right_wrist", (0.075, 0, -0.075)),
        Joint("right_fingertip", "right_palm", (0, 0.085, 0)),

        Joint("left_hip", "pelvis", (-0.12, 0, -0.02)),
        Joint("left_knee", "left_hip", (0, 0, -0.42)),
        Joint("left_ankle", "left_knee", (0, 0, -0.43)),
        Joint("left_hindfoot", "left_ankle", (0, -0.045, -0.035)),
        Joint("left_midfoot", "left_hindfoot", (0, 0.085, -0.015)),
        Joint("left_forefoot", "left_midfoot", (0, 0.075, -0.010)),
        Joint("left_mtp", "left_forefoot", (0, 0.040, 0)),
        Joint("left_toe", "left_mtp", (0, 0.050, 0)),

        Joint("right_hip", "pelvis", (0.12, 0, -0.02)),
        Joint("right_knee", "right_hip", (0, 0, -0.42)),
        Joint("right_ankle", "right_knee", (0, 0, -0.43)),
        Joint("right_hindfoot", "right_ankle", (0, -0.045, -0.035)),
        Joint("right_midfoot", "right_hindfoot", (0, 0.085, -0.015)),
        Joint("right_forefoot", "right_midfoot", (0, 0.075, -0.010)),
        Joint("right_mtp", "right_forefoot", (0, 0.040, 0)),
        Joint("right_toe", "right_mtp", (0, 0.050, 0)),
    ])
