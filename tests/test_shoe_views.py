"""Framing checks for the static three-person shoe diagnostic."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from camera_geometry import project_orthographic
from kinematics import make_dancer
from body_geometry import make_body_geometry
from shoe_geometry import shoe_mesh

data = json.loads(
    (ROOT / "data/pose_scene_observations.json").read_text()
)

assert len(data["frames"]) == 1, "This test targets the static fixture"

people = {
    person["id"]: person
    for person in data["frames"][0]["people"]
}
assert set(people) == {"flat", "demi", "pointed"}

geometry = make_body_geometry(make_dancer())


def shoe_vertices(person):
    vertices = []
    for side in ("left", "right"):
        points, _ = shoe_mesh(
            person["joints_world"],
            person["orientations_world"],
            side,
        )
        vertices.extend(points)
    return vertices


def bounds(points, padding=0.0):
    return (
        min(p[0] for p in points) - padding,
        min(p[1] for p in points) - padding,
        max(p[0] for p in points) + padding,
        max(p[1] for p in points) + padding,
    )


def outside_image(rect, width, height):
    left, top, right, bottom = rect
    return (
        right < 0 or left > width
        or bottom < 0 or top > height
    )


for pid, person in people.items():
    name = f"shoe_{pid}"
    camera = data["cameras"][name]
    width, height = camera["resolution"]

    assert width >= height, "Test assumes landscape, square-pixel cameras"

    target_pixels = [
        project_orthographic(point, camera)
        for point in shoe_vertices(person)
    ]

    left, top, right, bottom = bounds(target_pixels)

    assert left >= 0.05 * width, (name, "left clipping")
    assert right <= 0.95 * width, (name, "right clipping")
    assert top >= 0.05 * height, (name, "top clipping")
    assert bottom <= 0.95 * height, (name, "bottom clipping")

    pixels_per_meter = width / camera["ortho_scale"]

    for other_id, other in people.items():
        if other_id == pid:
            continue

        # Check the actual neighboring shoe meshes.
        other_pixels = [
            project_orthographic(point, camera)
            for point in shoe_vertices(other)
        ]

        assert outside_image(
            bounds(other_pixels), width, height
        ), (name, "neighboring shoes in view", other_id)

        # Check conservative bounds for the neighboring body.
        # Including the old foot capsules here makes this test
        # stricter; it does not make those capsules visible.
        positions = other["joints_world"]

        for volume in geometry:
            endpoints = [
                project_orthographic(positions[joint], camera)
                for joint in (volume.start, volume.end)
            ]

            rect = bounds(
                endpoints,
                padding=volume.radius * pixels_per_meter,
            )

            assert outside_image(
                rect, width, height
            ), (name, "neighboring body in view", other_id, volume.name)

    print(
        f"PASS: {name}: both shoes framed; "
        "neighboring actors outside the image"
    )

print("SHOE_VIEW_FRAMING_SUCCESS")
