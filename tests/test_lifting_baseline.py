"""Small independent projector fixtures for the oracle boundary/evaluator.

These tests do not render images or establish the user's Step 28 result. Their
axis-aligned cameras have hand-derived projections and known 3D points.
"""

import copy
import json
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from camera_geometry import project_orthographic
from orthographic_lift import solve_input
from run_lifting_baseline import (
    ASSISTANCE, CAMERA_FIELDS, assert_restricted_input, evaluate_case, export_cases,
)


def fixture():
    common = {"projection": "orthographic", "resolution": [800, 600], "ortho_scale": 4.0,
              "sensor_fit": "HORIZONTAL", "shift": [0.0, 0.0], "pixel_aspect": [1.0, 1.0],
              "resolution_percentage": 100}
    front = {**copy.deepcopy(common), "matrix_world": [
        [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 10.0], [0.0, 0.0, 0.0, 1.0]]}
    diagonal = {**copy.deepcopy(common), "matrix_world": [
        [0.0, 0.0, 1.0, 10.0], [0.0, 1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]}
    # Unrequested camera fields must not flow through the export boundary.
    front["joints_world"] = {"HIDDEN_CAMERA_TRUTH": [90.0, 91.0, 92.0]}
    frames = []
    for number in (1, 2):
        world = {"hip": [0.1 * number, 0.2, 0.9], "head": [-0.2, 0.1 * number, 1.8],
                 "foot": [0.15, -0.2 * number, 0.1]}
        # Hand-derived from the two camera bases, not the production projector.
        front_pixels = {name: [400.0 + 200.0 * x, 300.0 - 200.0 * y] for name, (x, y, z) in world.items()}
        diagonal_pixels = {name: [400.0 - 200.0 * z, 300.0 - 200.0 * y] for name, (x, y, z) in world.items()}
        frames.append({"frame": number, "sample_index": number - 1, "time_seconds": (number - 1) / 24,
                       "people": [{"id": "dancer_001", "joints_world": world,
                                   "root_position": [700.0, 800.0, 900.0],
                                   "local_rotations": {"HIDDEN_ROTATION": [1, 0, 0, 0]},
                                   "intent_label": "HIDDEN_INTENT"}],
                       "views": {
                           "front": {"image": "HIDDEN_IMAGE_PATH", "sha256": "HIDDEN_IMAGE_HASH",
                                     "joints_projected_pixels": {"dancer_001": front_pixels}},
                           "diagonal": {"image": "HIDDEN_IMAGE_PATH", "sha256": "HIDDEN_IMAGE_HASH",
                                        "joints_projected_pixels": {"dancer_001": diagonal_pixels}},
                       }})
    return {"schema": "dancemotion.observation.v2", "fps": 24,
            "cameras": {"front": front, "diagonal": diagonal}, "frames": frames,
            "source_manifest": "HIDDEN_MANIFEST", "source_sha256": "HIDDEN_SOURCE_HASH"}


def all_keys(value):
    if isinstance(value, dict):
        for key, nested in value.items():
            yield key
            yield from all_keys(nested)
    elif isinstance(value, list):
        for nested in value:
            yield from all_keys(nested)


class LiftingBaselineTests(unittest.TestCase):
    def setUp(self):
        self.truth = fixture()
        self.cases = export_cases(self.truth)

    def test_export_boundary_and_no_input_mutation(self):
        before = copy.deepcopy(self.truth)
        exported = export_cases(self.truth)
        self.assertEqual(self.truth, before)
        forbidden = {"joints_world", "root_position", "local_rotations", "intent_label", "surface_floor_clearances",
                     "source_manifest", "source_sha256", "image", "sha256", "position_world"}
        for data in exported.values():
            assert_restricted_input(data)
            self.assertEqual(data["assistance"], ASSISTANCE)
            self.assertFalse(forbidden.intersection(all_keys(data)))
            self.assertNotIn("HIDDEN_", json.dumps(data))
            for camera in data["cameras"].values():
                self.assertEqual(set(camera), CAMERA_FIELDS)
        exported["clean"]["frames"][0]["views"]["front"]["people"]["dancer_001"]["head"][0] = -999.0
        self.assertEqual(self.truth, before)
        self.assertNotEqual(exported["noise_1px"]["frames"][0]["views"]["front"]["people"]["dancer_001"]["head"][0], -999.0)

    def test_noise_is_deterministic_and_views_remain_synchronized(self):
        self.assertEqual(self.cases, export_cases(self.truth))
        offsets = []
        for clean, noisy in zip(self.cases["clean"]["frames"], self.cases["noise_1px"]["frames"]):
            self.assertEqual(clean["frame"], noisy["frame"])
            self.assertEqual(clean["time_seconds"], noisy["time_seconds"])
            for name in ("front", "diagonal"):
                self.assertEqual(noisy["views"][name]["time_seconds"], clean["time_seconds"])
                for joint, uv in clean["views"][name]["people"]["dancer_001"].items():
                    changed = noisy["views"][name]["people"]["dancer_001"][joint]
                    offsets.extend(changed[d] - uv[d] for d in range(2))
        self.assertTrue(any(abs(x) > 0.1 for x in offsets))
        self.assertGreater(len(set(offsets)), len(offsets) // 2)

    def test_all_cases_and_independent_known_clean_positions(self):
        for name, data in self.cases.items():
            with self.subTest(case=name):
                before = copy.deepcopy(data)
                output = solve_input(data)
                report = evaluate_case(data, output, self.truth)
                self.assertEqual(data, before)
                self.assertEqual(report["joint_count"], 6)
                self.assertEqual(report["frame_numbers"], [1, 2])
                self.assertEqual(report["time_seconds"], [0.0, 1 / 24])
                if name in ("clean", "noise_1px"):
                    self.assertEqual(report["estimated_count"], 6)
                    self.assertEqual(report["unobservable_count"], 0)
                    self.assertIsNotNone(report["error_3d_m"])
                    if name == "clean":
                        self.assertLess(report["error_3d_m"]["max"], 1e-12)
                        self.assertAlmostEqual(report["clean_error_bound_m"], math.sqrt(2) * 0.001 / 200 + 1e-9)
                    else:
                        self.assertGreater(report["error_3d_m"]["rmse"], 0.0)
                else:
                    self.assertEqual(report["estimated_count"], 0)
                    self.assertEqual(report["unobservable_count"], 6)
                    self.assertIsNone(report["error_3d_m"])
                    self.assertIsNone(report["reprojection_rms_px"])

    def test_duplicate_case_is_exact_artificial_duplicate(self):
        duplicate = self.cases["duplicated_view"]
        self.assertEqual(duplicate["cameras"]["front"], duplicate["cameras"]["front_copy"])
        for frame in duplicate["frames"]:
            self.assertEqual(frame["views"]["front"], frame["views"]["front_copy"])

    def test_hidden_fields_and_unsynchronized_input_are_rejected(self):
        data = copy.deepcopy(self.cases["clean"])
        data["joints_world"] = {}
        with self.assertRaisesRegex(ValueError, "Input: fields differ"):
            assert_restricted_input(data)
        data = copy.deepcopy(self.cases["clean"])
        data["frames"][0]["views"]["front"]["time_seconds"] += 1 / 24
        with self.assertRaisesRegex(ValueError, "timestamp mismatch"):
            assert_restricted_input(data)

    def test_stale_ids_timestamps_and_coverage_are_rejected(self):
        data = self.cases["clean"]
        mutations = [
            ("person identities", lambda d: d["frames"][0]["people"].update(other=d["frames"][0]["people"].pop("dancer_001"))),
            ("joint identities", lambda d: d["frames"][0]["people"]["dancer_001"].pop("head")),
            ("timestamp", lambda d: d["frames"][0].update(time_seconds=0.5)),
            ("Frame coverage", lambda d: d["frames"].pop()),
            ("views_used", lambda d: d["frames"][0]["people"]["dancer_001"]["head"].update(views_used=["front"])),
        ]
        for message, mutation in mutations:
            with self.subTest(error=message):
                output = solve_input(data)
                mutation(output)
                with self.assertRaisesRegex(ValueError, message):
                    evaluate_case(data, output, self.truth)

    def test_wrong_estimate_rejected_even_with_honestly_recomputed_residual(self):
        data = self.cases["noise_1px"]
        output = solve_input(data)
        record = output["frames"][0]["people"]["dancer_001"]["head"]
        record["position_world"][0] += 0.1
        squares = []
        for name, camera in data["cameras"].items():
            expected = data["frames"][0]["views"][name]["people"]["dancer_001"]["head"]
            projected = project_orthographic(record["position_world"], camera)
            squares.extend((projected[d] - expected[d]) ** 2 for d in range(2))
        record["reprojection_rms_px"] = math.sqrt(sum(squares) / len(data["cameras"]))
        with self.assertRaisesRegex(ValueError, "least-squares stationarity"):
            evaluate_case(data, output, self.truth)

    def test_incorrect_reported_reprojection_is_rejected(self):
        output = solve_input(self.cases["clean"])
        output["frames"][0]["people"]["dancer_001"]["head"]["reprojection_rms_px"] = 4.0
        with self.assertRaisesRegex(ValueError, "reported reprojection RMS"):
            evaluate_case(self.cases["clean"], output, self.truth)

    def test_clean_calibration_bound_is_enforced_against_supervisor_truth(self):
        output = solve_input(self.cases["clean"])
        shifted = copy.deepcopy(self.truth)
        shifted["frames"][0]["people"][0]["joints_world"]["head"][0] += 0.1
        with self.assertRaisesRegex(ValueError, "calibration-derived bound"):
            evaluate_case(self.cases["clean"], output, shifted)

    def test_reported_conditioning_cannot_change_the_clean_acceptance_bound(self):
        output = solve_input(self.cases["clean"])
        output["geometry"]["smallest_singular_value_px_per_m"] *= 2.0
        with self.assertRaisesRegex(ValueError, "geometry diagnostics differ"):
            evaluate_case(self.cases["clean"], output, self.truth)

    def test_degenerate_result_cannot_smuggle_an_estimated_point(self):
        for name in ("single_view", "duplicated_view"):
            with self.subTest(case=name):
                data = self.cases[name]
                output = solve_input(data)
                output["frames"][0]["people"]["dancer_001"]["head"]["position_world"] = [0.0, 0.0, 0.0]
                with self.assertRaisesRegex(ValueError, "without an invented point"):
                    evaluate_case(data, output, self.truth)


if __name__ == "__main__":
    unittest.main()
