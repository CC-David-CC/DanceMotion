"""Independent analytical cameras/points and invalid-input checks; no NumPy."""

import copy
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from orthographic_lift import ASSISTANCE, RANK_RELATIVE_THRESHOLD, solve_input, validate_input


def camera_yaw(angle, center=(0.0, 0.0, 10.0), width=1000, height=700, scale=5.0):
    """Camera rotation about world Y, built analytically, +Z points backward."""
    c, s = math.cos(angle), math.sin(angle)
    return {"projection": "orthographic", "resolution": [width, height], "ortho_scale": scale,
            "matrix_world": [[c, 0.0, s, center[0]], [0.0, 1.0, 0.0, center[1]],
                             [-s, 0.0, c, center[2]], [0.0, 0.0, 0.0, 1.0]],
            "sensor_fit": "HORIZONTAL", "shift": [0.0, 0.0], "pixel_aspect": [1.0, 1.0],
            "resolution_percentage": 100}


def project(point, camera):
    # Explicit column formulas, independent of the SVD/equation preparation.
    m = camera["matrix_world"]
    x, y, z = (point[d] - m[d][3] for d in range(3))
    horizontal = m[0][0] * x + m[1][0] * y + m[2][0] * z
    vertical = m[0][1] * x + m[1][1] * y + m[2][1] * z
    width, height = camera["resolution"]
    return [width / 2 + horizontal * width / camera["ortho_scale"],
            height / 2 - vertical * width / camera["ortho_scale"]]


def make_input(cameras=None, points=None):
    cameras = cameras or {"a": camera_yaw(0), "b": camera_yaw(math.pi / 2, (9, -2, 0))}
    points = points or {"person_a": {"joint_1": (1.25, -.4, .8), "joint_2": (-.7, .6, 1.9)},
                        "person_b": {"unfamiliar_joint_name": (-2.2, .9, -.5)}}
    frames = [{"frame": n, "time_seconds": (n - 1) / 24,
               "views": {name: {"time_seconds": (n - 1) / 24,
                                 "people": {pid: {joint: project(point, camera) for joint, point in joints.items()}
                                            for pid, joints in points.items()}}
                         for name, camera in cameras.items()}} for n in (1, 5)]
    return {"schema": "dancemotion.oracle_2d.v1", "case": "independent_test", "fps": 24,
            "assistance": list(ASSISTANCE), "cameras": cameras, "frames": frames}, points


class LiftTests(unittest.TestCase):
    def assert_unobservable(self, result):
        for frame in result["frames"]:
            for joints in frame["people"].values():
                for record in joints.values():
                    self.assertEqual(record["status"], "unobservable")
                    self.assertNotIn("position_world", record)
                    self.assertNotIn("reprojection_rms_px", record)
                    self.assertTrue(record["reason"])

    def test_analytical_perpendicular_cameras(self):
        data, truth = make_input()
        before = copy.deepcopy(data)
        result = solve_input(data)
        self.assertEqual(validate_input(data), result["geometry"])
        self.assertEqual(data, before)
        self.assertEqual(result["geometry"]["rank"], 3)
        # Pixel equations constrain X/Z once and Y twice, at 200 px/m.
        expected_singular = [200 * math.sqrt(2), 200, 200]
        for actual, expected in zip(result["geometry"]["singular_values_px_per_m"], expected_singular):
            self.assertAlmostEqual(actual, expected, places=10)
        self.assertAlmostEqual(result["geometry"]["condition_number"], math.sqrt(2), places=12)
        for frame in result["frames"]:
            for pid, joints in truth.items():
                for joint, point in joints.items():
                    record = frame["people"][pid][joint]
                    self.assertEqual(record["status"], "estimated")
                    self.assertLess(math.dist(record["position_world"], point), 1e-12)
                    self.assertLess(record["reprojection_rms_px"], 1e-11)

    def test_mixed_rotation_translation_and_pixel_scale(self):
        first = camera_yaw(.41, (3.2, -1.7, 7.4), 1200, 800, 4.7)
        second = camera_yaw(-.73, (-4.4, 2.1, 9.3), 940, 650, 6.2)
        # Apply a world Z rotation to every rotation column; include roll/pitch
        # rather than relying exclusively on a shared horizontal epipolar line.
        for camera, angle in ((first, -.32), (second, .57)):
            c, s = math.cos(angle), math.sin(angle)
            m = camera["matrix_world"]
            for col in range(3):
                a, b = m[0][col], m[1][col]
                m[0][col], m[1][col] = c * a - s * b, s * a + c * b
        data, truth = make_input({"rotated_a": first, "rotated_b": second})
        result = solve_input(data)
        for pid, joints in truth.items():
            for joint, point in joints.items():
                self.assertLess(math.dist(result["frames"][0]["people"][pid][joint]["position_world"], point), 2e-12)

    def test_one_pixel_perturbation_and_reprojection_convention(self):
        data, truth = make_input()
        data["frames"][0]["views"]["a"]["people"]["person_a"]["joint_1"][0] += 1.0
        result = solve_input(data)
        estimate = result["frames"][0]["people"]["person_a"]["joint_1"]
        error = math.dist(estimate["position_world"], truth["person_a"]["joint_1"])
        bound = 1 / result["geometry"]["smallest_singular_value_px_per_m"]
        self.assertAlmostEqual(error, .005, places=12)
        self.assertLessEqual(error, bound + 1e-12)
        # Inconsistent vertical observations are split by least squares.
        data, _ = make_input()
        data["frames"][0]["views"]["a"]["people"]["person_a"]["joint_1"][1] += 1.0
        result = solve_input(data)
        estimate = result["frames"][0]["people"]["person_a"]["joint_1"]
        self.assertAlmostEqual(estimate["reprojection_rms_px"], .5, places=12)

    def test_single_parallel_opposed_are_unobservable(self):
        cases = [{"a": camera_yaw(0)},
                 {"a": camera_yaw(0), "b": camera_yaw(0, (4, 2, -10))},
                 {"a": camera_yaw(0), "b": camera_yaw(math.pi, (4, 2, -10))}]
        for cameras in cases:
            with self.subTest(camera_count=len(cameras)):
                data, _ = make_input(cameras)
                result = solve_input(data)
                self.assertEqual(result["geometry"]["rank"], 2)
                self.assertIsNone(result["geometry"]["condition_number"])
                self.assert_unobservable(result)

    def test_near_parallel_rank_threshold_and_conditioning(self):
        data, _ = make_input({"a": camera_yaw(0), "b": camera_yaw(1e-10)})
        result = solve_input(data)
        self.assertEqual(result["geometry"]["rank"], 2)
        self.assert_unobservable(result)
        data, truth = make_input({"a": camera_yaw(0), "b": camera_yaw(1e-4)})
        result = solve_input(data)
        self.assertEqual(result["geometry"]["rank"], 3)
        self.assertAlmostEqual(result["geometry"]["condition_number"] * 1e-4, 2.0, places=7)
        self.assertLess(result["geometry"]["condition_number"], 1 / RANK_RELATIVE_THRESHOLD)
        self.assertLess(math.dist(result["frames"][0]["people"]["person_a"]["joint_1"]["position_world"],
                                  truth["person_a"]["joint_1"]), 1e-9)

    def test_rank_deficiency_in_rotated_world_basis(self):
        # Rank must not depend on whether the unconstrained direction happens
        # to be an axis. Exercise numerical null columns after dense rotations.
        for angle in (.137, .55, 1.28, -2.1):
            first = camera_yaw(angle)
            c, s = math.cos(.47), math.sin(.47)
            for col in range(3):
                a, b = first["matrix_world"][0][col], first["matrix_world"][1][col]
                first["matrix_world"][0][col], first["matrix_world"][1][col] = c * a - s * b, s * a + c * b
            second = copy.deepcopy(first)
            second["matrix_world"][0][3] = 4.3
            for cameras in ({"a": first}, {"a": first, "b": second}):
                with self.subTest(angle=angle, camera_count=len(cameras)):
                    data, _ = make_input(cameras)
                    result = solve_input(data)
                    self.assertEqual(result["geometry"]["rank"], 2)
                    self.assert_unobservable(result)

    def test_union_of_points_with_missing_observations(self):
        data, _ = make_input()
        del data["frames"][0]["views"]["b"]["people"]["person_a"]["joint_1"]
        del data["frames"][0]["views"]["a"]["people"]["person_b"]
        result = solve_input(data)
        points = result["frames"][0]["people"]
        self.assertEqual(points["person_a"]["joint_1"]["status"], "unobservable")
        self.assertEqual(points["person_a"]["joint_1"]["views_used"], ["a"])
        self.assertEqual(points["person_b"]["unfamiliar_joint_name"]["views_used"], ["b"])
        self.assertEqual(points["person_a"]["joint_2"]["status"], "estimated")
        del data["frames"][1]["views"]["b"]
        result = solve_input(data)
        self.assert_unobservable({"frames": [result["frames"][1]]})

    def test_forbidden_fields_and_malformed_inputs(self):
        data, _ = make_input()
        changes = [
            lambda d: d.update(joints_world={"hidden": [1, 2, 3]}),
            lambda d: d["frames"][0].update(root_position=[1, 2, 3]),
            lambda d: d["frames"][0]["views"]["a"].update(orientations_world={}),
            lambda d: d["cameras"]["a"].update(truth={}),
            lambda d: d["frames"][0]["views"]["a"]["people"]["person_a"].update(joint_1=[1, 2, 3]),
            lambda d: d.update(fps=True), lambda d: d.update(fps=0), lambda d: d.update(fps=24.5),
            lambda d: d["frames"][1].update(frame=1),
            lambda d: d["frames"][1].update(time_seconds=0.0),
            lambda d: d["frames"][0]["views"]["a"].update(time_seconds=.01),
            lambda d: d["frames"][0]["views"]["a"]["people"]["person_a"].update(joint_1=[math.nan, 1]),
            lambda d: d["frames"][0]["views"]["a"]["people"]["person_a"].update(joint_1=[True, 1]),
            lambda d: d["cameras"]["a"].update(shift=[.01, 0]),
            lambda d: d["cameras"]["a"].update(pixel_aspect=[2, 1]),
            lambda d: d["cameras"]["a"].update(resolution=[500, 700]),
            lambda d: d["cameras"]["a"]["matrix_world"][0].__setitem__(0, 2),
            lambda d: d["cameras"]["a"]["matrix_world"][0].__setitem__(1, .01),
            lambda d: d["cameras"]["a"]["matrix_world"][0].__setitem__(0, -1),
            lambda d: d["cameras"]["a"]["matrix_world"][3].__setitem__(3, 0),
            lambda d: d.update(assistance=[]),
        ]
        for i, change in enumerate(changes):
            with self.subTest(corruption=i):
                broken = copy.deepcopy(data)
                change(broken)
                with self.assertRaises(ValueError):
                    solve_input(broken)

    def test_cli_schema_boundary_and_exclusive_output(self):
        data, _ = make_input()
        solver = ROOT / "src" / "orthographic_lift.py"
        with tempfile.TemporaryDirectory(prefix="lift-cli-test-", dir=ROOT) as temporary:
            folder = Path(temporary)
            source, output = folder / "input.json", folder / "output.json"
            source.write_text(json.dumps(data), encoding="utf-8")

            def run(destination=output):
                return subprocess.run([sys.executable, "-B", str(solver), str(source), str(destination)],
                                      cwd=ROOT, capture_output=True, text=True, timeout=30)

            completed = run()
            self.assertEqual(completed.returncode, 0, completed.stderr)
            original = output.read_bytes()
            self.assertEqual(json.loads(original)["schema"], "dancemotion.lifted_joints.v1")
            completed = run()
            self.assertNotEqual(completed.returncode, 0)
            self.assertIn("Output already exists", completed.stderr)
            self.assertEqual(output.read_bytes(), original)
            duplicate = folder / "duplicate-result.json"
            source.write_text('{"schema":"first","schema":"second"}', encoding="utf-8")
            completed = run(duplicate)
            self.assertNotEqual(completed.returncode, 0)
            self.assertIn("Duplicate JSON object key", completed.stderr)
            self.assertFalse(duplicate.exists())
            source.write_text(json.dumps(data), encoding="utf-8")
            with tempfile.TemporaryDirectory(prefix="lift-outside-test-") as outside:
                destination = Path(outside) / "forbidden.json"
                completed = run(destination)
                self.assertNotEqual(completed.returncode, 0)
                self.assertIn("inside this project", completed.stderr)
                self.assertFalse(destination.exists())


if __name__ == "__main__":
    unittest.main()
