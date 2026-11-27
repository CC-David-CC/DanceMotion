"""Controlled overlap mathematics; no Blender visibility evidence is fabricated."""

import copy
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from make_occlusion_sequence import (BASE_PLACEMENTS, TRANSLATIONS, WITNESSES,
                                     analyze_clip, build_clip, separating_axis_gap)
from make_releve_sequence import build_clip as build_releve


class OcclusionSequenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clip = build_clip()
        cls.report = analyze_clip(cls.clip)

    def test_only_constant_root_translation_changes_canonical_states(self):
        original = build_releve()
        self.assertEqual(len(self.clip["frames"]), 96)
        self.assertEqual(self.clip["fps"], 24)
        for new_frame, old_frame in zip(self.clip["frames"], original["frames"]):
            self.assertEqual(new_frame["frame"], old_frame["frame"])
            for new, old in zip(new_frame["people"], old_frame["people"]):
                self.assertEqual(new["id"], old["id"])
                self.assertEqual(new["local_rotations"], old["local_rotations"])
                self.assertEqual(new["intent_label"], old["intent_label"])
                observed_shift = tuple(a - b for a, b in zip(new["root_position"], old["root_position"]))
                self.assertLess(math.dist(observed_shift, TRANSLATIONS[new["id"]]), 1e-12)
        self.assertLess(self.report["maximum_material_anchor_drift_m"], 1e-12)
        self.assertGreaterEqual(self.report["minimum_active_surface_clearance_m"], -1e-12)

    def test_separation_overlap_and_independent_witness_geometry(self):
        reports = self.report["actor_pair_separation"].values()
        self.assertGreaterEqual(min(r["minimum_separating_axis_gap_m"] for r in reports), .35 - 1e-12)
        self.assertGreater(min(r["minimum_diagonal_horizontal_gap_px"] for r in reports), 19.0)
        self.assertTrue(all(x > 250 for x in self.report["minimum_front_pair_bound_intersection_pixels"]))
        height = self.report["pelvis_ray_geometry_precheck"]["intersection_height_above_foreground_pelvis_m"]
        self.assertGreater(height[0], .40)
        self.assertLess(height[1], .48)
        self.assertEqual(len(WITNESSES), 6)
        self.assertEqual(sum(w["target_id"] != w["expected_owner_id"] for w in WITNESSES), 1)
        controls = self.report["six_control_geometry_prechecks"]["controls"]
        self.assertEqual(len(controls), 6)
        self.assertTrue(all(c["sample_count"] == 96 for c in controls))
        self.assertEqual(sum(c["foreground_segment_axis_checks"] for c in controls), 96)
        self.assertNotIn("first_surface_owner", self.clip["frames"][0])
        self.assertIn("NOT_VALIDATED", self.report["status"])

    def test_aabb_positive_gap_is_a_sufficient_not_necessary_proof(self):
        first = [[-1, -1, 0], [1, 1, 2]]
        disjoint = [[2, -.5, .5], [3, .5, 1.5]]
        axis, gap = separating_axis_gap(first, disjoint)
        self.assertEqual(axis, 0)
        self.assertEqual(gap, 1)
        _, overlapping = separating_axis_gap(first, first)
        self.assertLessEqual(overlapping, 0)
        touching = [[1, -.5, .5], [2, .5, 1.5]]
        self.assertEqual(separating_axis_gap(first, touching)[1], 0)

    def test_corruptions_cannot_hide_in_a_new_scene_layout(self):
        mutations = [
            lambda c: c["frames"].pop(),
            lambda c: c["frames"][1].update(frame=1),
            lambda c: c["frames"][10]["people"][0]["root_position"].__setitem__(1, 1.4),
            lambda c: c["frames"][40]["people"][1]["root_position"].__setitem__(0, -1.55),
            lambda c: c["frames"][30]["people"][0]["local_rotations"].update(left_ankle=[1, 0, 0, 0]),
            lambda c: c["frames"][3]["people"][2].update(id="unknown"),
            lambda c: c["motion"]["constant_world_translation_m"]["dancer_001"].__setitem__(1, 0.0),
        ]
        for index, mutate in enumerate(mutations):
            with self.subTest(corruption=index):
                clip = copy.deepcopy(self.clip)
                mutate(clip)
                with self.assertRaises(ValueError):
                    analyze_clip(clip)


if __name__ == "__main__":
    unittest.main()
