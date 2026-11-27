import sys
from pathlib import Path
from collections import Counter

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from kinematics import make_dancer
from shoe_geometry import shoe_mesh

rig = make_dancer()
positions, orientations = rig.forward(
    root_position=(0, 0, 1)
)

for side in ("left", "right"):
    vertices, faces = shoe_mesh(
        positions, orientations, side
    )

    directed = Counter()

    for a, b, c in faces:
        for u, v in ((a, b), (b, c), (c, a)):
            directed[(u, v)] += 1

    # Each edge has one triangle on either side,
    # with opposing edge directions.
    assert all(
        count == 1 and directed[(v, u)] == 1
        for (u, v), count in directed.items()
    )

    origin = vertices[0]
    volume = 0.0

    for i, j, k in faces:
        a, b, c = [
            tuple(vertex[d] - origin[d] for d in range(3))
            for vertex in (
                vertices[i],
                vertices[j],
                vertices[k],
            )
        ]

        cross = (
            b[1]*c[2] - b[2]*c[1],
            b[2]*c[0] - b[0]*c[2],
            b[0]*c[1] - b[1]*c[0],
        )

        volume += sum(
            a[d] * cross[d] for d in range(3)
        ) / 6

    assert volume > 0, (
        f"{side}: inward-facing or invalid surface"
    )

    print(
        f"{side}: {len(vertices)} vertices, "
        f"{len(faces)} triangles, "
        f"signed volume={volume:.6f} m³"
    )

print("PASS: Consistent outward-facing closed shoe meshes")
