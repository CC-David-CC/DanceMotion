"""Verify Blender annotations against independent projection."""

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from camera_geometry import project_orthographic


def load(path):
    return json.loads(path.read_text())


def verify(label, observations, cameras, expected_count):
    maximum_error = 0.0
    count = 0

    for joints, camera_views in observations:
        for name, view in camera_views.items():

            camera = {
                **cameras[name],
            }

            for joint, expected in view["joints_pixels"].items():
                actual = project_orthographic(
                    joints[joint],
                    camera,
                )

                error = math.dist(actual, expected)

                assert math.isfinite(error)

                maximum_error = max(maximum_error, error)
                count += 1

    print(f"{label}:")
    print("  Points tested:", count)
    print("  Maximum error:", maximum_error, "pixels")

    assert count == expected_count
    assert maximum_error < 0.001

    print("  PASS")


# Original three-camera dataset.
frames = load(
    ROOT / "data/first_dancer/motion.json"
)

cameras = load(
    ROOT / "data/first_dancer/cameras.json"
)

observations = [
    (frame["joints_world"], frame["cameras"])
    for frame in frames
]

verify(
    "Original dancer",
    observations,
    cameras,
    expected_count=1440,
)


# New handstand dataset.
handstand = load(
    ROOT / "data/handstand/ground_truth.json"
)

handstand_cameras = handstand["cameras"]

verify(
    "Handstand",
    [
        (
            handstand["joints_world"],
            handstand_cameras,
        )
    ],
    handstand_cameras,
    expected_count=72,
)


# Confirm views aren't duplicates.
front = handstand_cameras["front"]["joints_pixels"]
side = handstand_cameras["side"]["joints_pixels"]

assert abs(
    front["left_palm"][0] - side["left_palm"][0]
) > 10

print()
print("PASS: Camera viewpoints differ")
print("PASS: 1,512 independently verified projections")
