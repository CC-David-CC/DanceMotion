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

assert data["schema"] == "dancemotion.observation.v1"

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
    contacts = person["contact_points_world"]
    clearances = person["capsule_floor_clearances"]

    heel = contacts["left_heel"][2]
    forefoot = contacts["left_forefoot"][2]
    minimum = min(clearances.values())

    print(
        f"{pid:10s} "
        f"heel={heel:+.4f} "
        f"forefoot={forefoot:+.4f} "
        f"minimum={minimum:+.4f}"
    )

    assert minimum >= -1e-7

print()
print("MULTIPERSON_PROJECTION_SUCCESS")
