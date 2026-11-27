"""Procedural ballet-shoe surface driven by canonical FK.

One connected shoe mesh per foot. No individual toe geometry.
Dimensions are provisional, in meters.
"""

import math
from kinematics import add, rotate


# Joint, longitudinal offset, half-width, half-height.
# Ordered heel -> toe.
STATIONS = (
    ("hindfoot", -0.028, 0.028, 0.025),
    ("hindfoot",  0.000, 0.039, 0.036),
    ("midfoot",   0.000, 0.042, 0.036),
    ("forefoot",  0.000, 0.049, 0.040),
    ("mtp",       0.000, 0.047, 0.040),
    ("toe",       0.000, 0.035, 0.032),
    ("toe",       0.028, 0.014, 0.014),
)


def shoe_mesh(positions, orientations, side, radial=12):
    """Return vertices and triangles for a closed shoe surface."""

    if side not in ("left", "right"):
        raise ValueError("Invalid foot")

    if radial < 3:
        raise ValueError("Need at least three radial samples")

    vertices = []
    faces = []
    centers = []

    for joint, forward, width, height in STATIONS:
        name = f"{side}_{joint}"

        origin = positions[name]
        orientation = orientations[name]

        center = add(
            origin,
            rotate(orientation, (0, forward, 0))
        )

        centers.append(center)

        for k in range(radial):
            angle = 2 * math.pi * k / radial

            local = (
                width * math.cos(angle),
                forward,
                height * math.sin(angle),
            )

            vertices.append(
                add(origin, rotate(orientation, local))
            )

    rings = len(STATIONS)

    for ring in range(rings - 1):
        for k in range(radial):
            a = ring * radial + k
            b = ring * radial + (k + 1) % radial
            c = (ring + 1) * radial + k
            d = (ring + 1) * radial + (k + 1) % radial

            faces.append((a, c, b))
            faces.append((b, c, d))

    # Close both ends.
    rear = len(vertices)
    vertices.append(centers[0])

    front = len(vertices)
    vertices.append(centers[-1])

    last = (rings - 1) * radial

    for k in range(radial):
        next_k = (k + 1) % radial

        faces.append((rear, k, next_k))
        faces.append((
            front,
            last + next_k,
            last + k,
        ))

    return vertices, faces
