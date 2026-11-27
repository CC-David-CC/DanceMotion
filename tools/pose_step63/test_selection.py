"""Constructed, analytic tests for pose selection; these are not native evidence."""

import copy
import json
import math
import unittest

from dm63_selection import select_pose_atlas


NAMES = [f"joint_{index:02d}" for index in range(32)]


def sample(frame, x, *, active_joint=None):
    return {"source_frame": frame, "time_seconds": (frame - 1) / 100.0,
            "joints_root_relative_m": {
                name: [x if active_joint is None or name == active_joint else 0.0, 0.0, 0.0]
                for name in NAMES}}


class AnalyticSelectionTests(unittest.TestCase):
    def test_farthest_point_order_and_complete_analytic_coverage(self):
        rows = [sample(index + 1, x) for index, x in enumerate((0, 2, 4, 6, 8, 10))]
        result = select_pose_atlas(rows, count=3)
        self.assertEqual([row["source_frame"] for row in result["selection_order"]], [1, 6, 3])
        self.assertEqual(result["selected_source_frames"], [1, 3, 6])
        self.assertEqual([row["novelty_rms_to_previous_selection_m"]
                          for row in result["selection_order"]], [None, 10.0, 4.0])
        coverage = result["coverage"]
        self.assertEqual(coverage["source_sample_count"], 6)
        self.assertEqual(coverage["max_nearest_rms_m"], 2.0)
        self.assertEqual(coverage["max_joint_residual_m"], 2.0)
        self.assertEqual(coverage["nearest_rms_m"]["mean"], 1.0)
        self.assertAlmostEqual(coverage["nearest_rms_m"]["rms"], math.sqrt(2))
        self.assertEqual(coverage["nearest_rms_m"]["p50"], 0.0)
        self.assertEqual(coverage["nearest_rms_m"]["p90"], 2.0)
        self.assertEqual([row["assigned_source_sample_count"]
                          for row in coverage["by_selected_frame"]], [2, 2, 2])
        self.assertEqual([row["nearest_rms_m"] for row in coverage["nearest_representatives"]],
                         [0.0, 2.0, 0.0, 2.0, 2.0, 0.0])
        # The frame halfway between the first and third pose maps to the earlier
        # representative, independently of the FPS insertion order.
        self.assertEqual(coverage["nearest_representatives"][1]["selected_source_frame"], 1)
        for joint in NAMES:
            self.assertEqual(coverage["by_joint"][joint]["max"], 2.0)
            self.assertEqual(result["movement_ranges"][joint]["axis_span_xyz_m"], [10.0, 0.0, 0.0])
            self.assertEqual(result["movement_ranges"][joint]["max_displacement_from_first_pose_m"], 10.0)

    def test_metric_is_rms_per_joint_not_per_coordinate(self):
        result = select_pose_atlas([sample(1, 0), sample(2, 8, active_joint=NAMES[0])], count=1)
        coverage = result["coverage"]
        self.assertAlmostEqual(coverage["max_nearest_rms_m"], 8.0 / math.sqrt(32))
        self.assertEqual(coverage["max_joint_residual_m"], 8.0)
        self.assertEqual(coverage["worst_joint"]["joint"], NAMES[0])
        self.assertEqual(coverage["by_joint"][NAMES[0]]["mean"], 4.0)
        self.assertEqual(coverage["by_joint"][NAMES[1]]["max"], 0.0)

    def test_euclidean_xyz_distance(self):
        rows = [sample(1, 0), sample(2, 0)]
        for name in NAMES:
            rows[1]["joints_root_relative_m"][name] = [3.0, 4.0, 12.0]
        result = select_pose_atlas(rows, count=1)
        self.assertEqual(result["coverage"]["max_nearest_rms_m"], 13.0)
        self.assertEqual(result["coverage"]["max_joint_residual_m"], 13.0)

    def test_exact_tie_chooses_earliest_original_frame(self):
        rows = [sample(4, 0), sample(3, -1), sample(1, 0), sample(2, 1)]
        result = select_pose_atlas(rows, count=3)
        self.assertEqual([row["source_frame"] for row in result["selection_order"]], [1, 2, 3])
        self.assertEqual(result, select_pose_atlas(list(reversed(rows)), count=3))

    def test_duplicate_poses_do_not_invent_diversity(self):
        rows = [sample(index, 0) for index in range(1, 9)]
        result = select_pose_atlas(rows)
        self.assertEqual(result["selected_source_frames"], [1, 2, 3, 4, 5, 6])
        self.assertEqual(result["exact_distinct_pose_count"], 1)
        self.assertEqual(result["selected_exact_distinct_pose_count"], 1)
        self.assertEqual([row["novelty_rms_to_previous_selection_m"]
                          for row in result["selection_order"]], [None, 0, 0, 0, 0, 0])
        coverage = result["coverage"]
        self.assertEqual(coverage["max_nearest_rms_m"], 0.0)
        self.assertEqual([row["assigned_source_sample_count"]
                          for row in coverage["by_selected_frame"]], [8, 0, 0, 0, 0, 0])
        self.assertIsNone(coverage["by_selected_frame"][1]["nearest_rms_m"]["mean"])
        json.dumps(result, allow_nan=False)

    def test_near_identical_poses_are_measured_without_thresholds(self):
        rows = [sample(index + 1, index * 1e-12) for index in range(6)]
        result = select_pose_atlas(rows, count=2)
        self.assertEqual(result["selected_source_frames"], [1, 6])
        self.assertAlmostEqual(result["selection_order"][1]["novelty_rms_to_previous_selection_m"],
                               5e-12, delta=1e-25)
        self.assertAlmostEqual(result["coverage"]["max_nearest_rms_m"], 2e-12, delta=1e-25)
        self.assertGreater(result["coverage"]["max_nearest_rms_m"], 0)

    def test_translation_is_removed_by_the_callers_root_centering(self):
        def centered_rows(translation):
            rows = []
            for frame, bend in enumerate((0, 3, 8, 12, 17, 25), start=1):
                root = [translation[0] + frame, translation[1] - frame, translation[2] + 2 * frame]
                world = {name: [root[0] + index + (bend if index else 0),
                                root[1] + 2 * index, root[2] - index]
                         for index, name in enumerate(NAMES)}
                relative = {name: [point[axis] - root[axis] for axis in range(3)]
                            for name, point in world.items()}
                rows.append({"source_frame": frame, "time_seconds": frame / 100,
                             "joints_root_relative_m": relative})
            return rows
        first = select_pose_atlas(centered_rows([0, 0, 0]), count=3)
        second = select_pose_atlas(centered_rows([100, -250, 400]), count=3)
        self.assertEqual(first, second)

    def test_world_orientation_is_retained(self):
        first, second = sample(1, 1), sample(2, 0)
        for name in NAMES:
            second["joints_root_relative_m"][name] = [0, 1, 0]
        result = select_pose_atlas([first, second], count=1)
        self.assertAlmostEqual(result["coverage"]["max_nearest_rms_m"], math.sqrt(2))

    def test_original_timestamps_are_preserved_without_mutating_input(self):
        rows = [sample(frame, frame * 2) for frame in (2, 5, 11, 21, 31, 42)]
        rows[0]["time_seconds"] = 0.010000000000001
        original = copy.deepcopy(rows)
        result = select_pose_atlas(rows, count=3)
        self.assertEqual(rows, original)
        timestamp_by_frame = {row["source_frame"]: row["time_seconds"] for row in rows}
        for entry in result["selection_order"]:
            self.assertEqual(entry["time_seconds"], timestamp_by_frame[entry["source_frame"]])
        self.assertTrue(set(result["selected_source_frames"]) <= set(timestamp_by_frame))

    def test_all_1401_source_rows_receive_coverage_assignments(self):
        rows = [sample(frame, (frame - 1) / 1000) for frame in range(1, 1402)]
        result = select_pose_atlas(rows)
        coverage = result["coverage"]
        self.assertEqual(result["source_sample_count"], 1401)
        self.assertEqual(len(result["selected_source_frames"]), 6)
        self.assertEqual([row["source_frame"] for row in coverage["nearest_representatives"]],
                         list(range(1, 1402)))
        self.assertEqual(sum(row["assigned_source_sample_count"]
                             for row in coverage["by_selected_frame"]), 1401)
        self.assertEqual(coverage["nearest_rms_m"]["count"], 1401)
        for joint in NAMES:
            self.assertEqual(coverage["by_joint"][joint]["count"], 1401)
        json.dumps(result, allow_nan=False)


class InvalidInputTests(unittest.TestCase):
    def setUp(self):
        self.rows = [sample(index, index) for index in range(1, 7)]

    def test_invalid_counts(self):
        for count in (0, -1, 7, True, 1.5, "2", None):
            with self.subTest(count=count), self.assertRaises(ValueError):
                select_pose_atlas(self.rows, count=count)
        with self.assertRaises(ValueError):
            select_pose_atlas(self.rows[:2], count=3)

    def test_nonempty_list_required(self):
        for rows in ([], {}, None, tuple(self.rows)):
            with self.subTest(rows=type(rows)), self.assertRaises(ValueError):
                select_pose_atlas(rows)

    def test_nonfinite_or_non_numeric_coordinates(self):
        for value in (float("nan"), float("inf"), -float("inf"), True, "3", None):
            rows = copy.deepcopy(self.rows)
            rows[0]["joints_root_relative_m"][NAMES[0]][0] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                select_pose_atlas(rows)

    def test_exact_joint_count_and_consistent_names(self):
        rows = copy.deepcopy(self.rows)
        del rows[1]["joints_root_relative_m"][NAMES[0]]
        with self.assertRaises(ValueError):
            select_pose_atlas(rows)
        rows = copy.deepcopy(self.rows)
        rows[1]["joints_root_relative_m"]["replacement"] = rows[1]["joints_root_relative_m"].pop(NAMES[0])
        with self.assertRaises(ValueError):
            select_pose_atlas(rows)

    def test_coordinate_shape(self):
        for point in ([1, 2], [1, 2, 3, 4], "123", None):
            rows = copy.deepcopy(self.rows)
            rows[0]["joints_root_relative_m"][NAMES[0]] = point
            with self.subTest(point=point), self.assertRaises(ValueError):
                select_pose_atlas(rows)

    def test_invalid_source_frames(self):
        for value in (0, -1, True, 1.5, "1", 2):
            rows = copy.deepcopy(self.rows)
            rows[0]["source_frame"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                select_pose_atlas(rows)

    def test_timestamp_validation(self):
        for value in (float("nan"), float("inf"), True, "0", 0.01, 100):
            rows = copy.deepcopy(self.rows)
            rows[0]["time_seconds"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                select_pose_atlas(rows)

    def test_schema_has_no_aliases_or_unknown_fields(self):
        rows = copy.deepcopy(self.rows)
        rows[0]["joints"] = rows[0].pop("joints_root_relative_m")
        with self.assertRaises(ValueError):
            select_pose_atlas(rows)
        rows = copy.deepcopy(self.rows)
        rows[0]["hidden_pose"] = {}
        with self.assertRaises(ValueError):
            select_pose_atlas(rows)


if __name__ == "__main__":
    unittest.main(verbosity=2)
