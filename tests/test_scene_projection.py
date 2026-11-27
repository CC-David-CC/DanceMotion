"""Verify multi-person synthetic scene annotations."""

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from camera_geometry import project_orthographic

path = ROOT / "data/pose_scene_observations.json"
data = json.loads(path.read_text())

assert data["schema"] == "dancemotion.observation.v2"
assert data["surface_geometry"]["model"] == "capsules_and_ballet_slipper_mesh.v1"
assert len(data["surface_geometry"]["body_capsules"]) == 25

cameras = data["cameras"]
frames = data["frames"]

maximum_error = 0.0
tested = 0

print("Cameras:", list(cameras))
print("Frames:", len(frames))

for frame in frames:
    people = {
        person["id"]: person
        for person in frame["people"]
    }

    assert len(people) == len(frame["people"])

    for camera_name, camera in cameras.items():
        view = frame["views"][camera_name]
        observations = view["joints_projected_pixels"]

        assert set(observations) == set(people)

        image = ROOT / view["image"]
        assert image.is_file(), image

        for person_id, landmarks in observations.items():
            world = people[person_id]["joints_world"]

            assert set(landmarks) == set(world)

            for joint_name, expected in landmarks.items():
                actual = project_orthographic(
                    world[joint_name],
                    camera,
                )

                error = math.dist(actual, expected)

                assert math.isfinite(error)

                maximum_error = max(
                    maximum_error, error
                )

                tested += 1

expected_count = sum(
    len(person["joints_world"])
    for frame in frames
    for person in frame["people"]
) * len(cameras)

print()
print("Projections tested:", tested)
print("Maximum error:", maximum_error)

assert tested == expected_count
assert maximum_error < 0.001

print()
print("Foot contact measurements:")

for person in frames[0]["people"]:
    pid = person["id"]
    regions = person["shoe_region_samples"]
    clearances = person["surface_floor_clearances"]

    heel = regions["left_heel"]["clearance"]
    forefoot = regions["left_forefoot"]["clearance"]
    minimum = min(clearances.values())

    print(
        f"{pid:10s} "
        f"heel={heel:+.4f} "
        f"forefoot={forefoot:+.4f} "
        f"minimum={minimum:+.4f}"
    )

    assert minimum >= -1e-7
    expected_gap = {"flat": 0.0, "demi": 0.0, "pointed": 0.15}[pid]
    assert len(clearances) == 27
    for side in ("left", "right"):
        assert abs(clearances[f"{side}_shoe"] - expected_gap) < 1e-8
    if pid == "flat":
        assert abs(heel) < 1e-8 and abs(forefoot) < 1e-8
    elif pid == "demi":
        assert heel > 0.08 and abs(forefoot) < 1e-8

print()
print("MULTIPERSON_PROJECTION_SUCCESS")
