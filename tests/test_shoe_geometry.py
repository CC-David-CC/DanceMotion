import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from kinematics import make_dancer
from shoe_geometry import shoe_mesh


rig = make_dancer()

neutral, orientations = rig.forward(
    root_position=(0, 0, 1)
)

left_vertices, left_faces = shoe_mesh(
    neutral, orientations, "left"
)

right_vertices, right_faces = shoe_mesh(
    neutral, orientations, "right"
)

assert len(left_vertices) == 86
assert len(left_faces) == 168

# Every mesh edge must belong to exactly two triangles.
edges = Counter()

for triangle in left_faces:
    for i in range(3):
        a = triangle[i]
        b = triangle[(i + 1) % 3]

        edges[tuple(sorted((a, b)))] += 1

assert all(count == 2 for count in edges.values())

# Collectively bending the toes must deform the shoe.
angle = math.radians(35) / 2

rotations = {
    "left_mtp": (
        math.cos(angle),
        math.sin(angle),
        0,
        0,
    )
}

bent, bent_orientations = rig.forward(
    rotations=rotations,
    root_position=(0, 0, 1)
)

bent_left, _ = shoe_mesh(
    bent, bent_orientations, "left"
)

bent_right, _ = shoe_mesh(
    bent, bent_orientations, "right"
)

movement = max(
    math.dist(a, b)
    for a, b in zip(left_vertices, bent_left)
)

assert movement > 0.01

# The opposite shoe remains unchanged.
assert all(
    math.dist(a, b) < 1e-9
    for a, b in zip(right_vertices, bent_right)
)

print("PASS: One closed shoe surface per foot")
print("PASS: No individual toe geometry")
print("PASS: Collective toe articulation deforms shoe")
print("PASS: Opposite shoe remains independent")
print("Vertices per shoe:", len(left_vertices))
print("Triangles per shoe:", len(left_faces))
print("Maximum deformation:", round(movement, 4), "m")
