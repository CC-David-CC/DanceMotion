"""Pure input/architecture tests. These are NOT native Blender playback tests.

The exporter itself reopens its native output and audits every source sample
when it is actually run in Blender. No fake-bpy pass can substitute for that.
"""
import ast
import copy
import hashlib
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from inspection_scene import (plan_scene, pose_state, validate_reference,
                              compare_camera_reference, flat_points)
from kinematics import make_dancer
from surface_geometry import body_capsules
from make_occlusion_sequence import build_clip


def small_clip(count=1):
    return {"schema": "dancemotion.scene.v1", "fps": 24, "frames": [
        {"frame": number, "people": [
            {"id": f"dancer_{i:03d}", "root_position": [i*2.0, 0.0, 0.97],
             "local_rotations": {}} for i in range(1, count+1)]}
        for number in (1, 37, 73)]}


class InspectionPlanTests(unittest.TestCase):
    def test_one_through_ten_plan_same_model(self):
        for count in range(1, 11):
            with self.subTest(count=count):
                plan = plan_scene(small_clip(count))
                self.assertEqual(len(plan["ids"]), count)
                self.assertEqual(plan["person_states"], 3*count)
                self.assertEqual(len(plan["camera_names"]), count+3)

    def test_sparse_frames_not_renumbered(self):
        self.assertEqual(plan_scene(small_clip())["frames"], [1, 37, 73])

    def test_plan_does_not_mutate_canonical_clip(self):
        clip = small_clip(3)
        before = copy.deepcopy(clip)
        plan_scene(clip)
        self.assertEqual(clip, before)

    def test_presence_is_explicit_not_identity_reassignment(self):
        clip = small_clip(2)
        clip["frames"][1]["people"] = []
        clip["frames"][2]["people"] = clip["frames"][2]["people"][1:]
        self.assertEqual(plan_scene(clip)["presence"],
                         {"dancer_001": [1], "dancer_002": [1, 73]})

    def test_empty_whole_clip_rejected(self):
        clip = small_clip()
        for frame in clip["frames"]:
            frame["people"] = []
        with self.assertRaises(ValueError): plan_scene(clip)

    def test_duplicate_identity_rejected(self):
        clip = small_clip(2)
        clip["frames"][0]["people"][1]["id"] = "dancer_001"
        with self.assertRaises(ValueError): plan_scene(clip)

    def test_nonfinite_state_rejected(self):
        clip = small_clip()
        clip["frames"][0]["people"][0]["root_position"][0] = float("nan")
        with self.assertRaises(ValueError): plan_scene(clip)

    def test_invalid_clock_rejected(self):
        for fps in (True, 0, -24, 23.976):
            clip = small_clip()
            clip["fps"] = fps
            with self.subTest(fps=fps), self.assertRaises(ValueError): plan_scene(clip)

    def test_288_original_states_use_same_canonical_surfaces(self):
        rig = make_dancer()
        capsules = body_capsules(rig)
        clip = build_clip()
        self.assertEqual(plan_scene(clip)["person_states"], 288)
        for frame in clip["frames"]:
            for person in frame["people"]:
                positions, surface = pose_state(rig, capsules, person)
                self.assertEqual(len(positions), 32)
                self.assertGreaterEqual(surface["minimum_clearance"], -1e-12)
                for mesh in surface["shoes"].values():
                    self.assertEqual(len(mesh["vertices"]), 86)
                    self.assertEqual(len(mesh["faces"]), 168)

    def test_penetration_not_repaired_by_export(self):
        person = small_clip()["frames"][0]["people"][0]
        person["root_position"][2] -= 1.0
        rig = make_dancer()
        with self.assertRaises(ValueError): pose_state(rig, body_capsules(rig), person)

    def test_vertex_flattening_preserves_xyz_order(self):
        self.assertEqual(flat_points([(1,2,3),(4,5,6)]), [1.,2.,3.,4.,5.,6.])


class CameraReferenceTests(unittest.TestCase):
    def setUp(self):
        self.plan = plan_scene(small_clip())
        cam = {"projection": "orthographic", "resolution": [1100, 750],
               "ortho_scale": 5.8, "matrix_world": [[1,0,0,0],[0,1,0,7],[0,0,1,2.4],[0,0,0,1]],
               "sensor_fit": "HORIZONTAL", "shift": [0.0,0.0],
               "pixel_aspect": [1.0,1.0], "resolution_percentage": 100}
        self.cameras = {n: copy.deepcopy(cam) for n in self.plan["camera_names"]}
        self.reference = {"schema": "dancemotion.observation.v2", "source_sha256": "a"*64,
                          "cameras": self.cameras}
        self.actual = {n: {**copy.deepcopy(c), "type":"ORTHO"} for n,c in self.cameras.items()}

    def test_same_reference_accepted(self):
        cams = validate_reference(self.reference, "a"*64, self.plan)
        self.assertEqual(compare_camera_reference(self.actual, cams), 0.0)

    def test_other_source_rejected(self):
        with self.assertRaises(ValueError): validate_reference(self.reference, "b"*64, self.plan)

    def test_added_inspector_not_allowed_in_capture_reference(self):
        self.reference["cameras"]["inspection_camera"] = {}
        with self.assertRaises(ValueError): validate_reference(self.reference, "a"*64, self.plan)

    def test_camera_motion_rejected(self):
        self.actual["front"]["matrix_world"][0][3] += 1
        with self.assertRaises(ValueError): compare_camera_reference(self.actual, self.cameras)

    def test_changed_lens_or_resolution_rejected(self):
        for field, value in (("ortho_scale", 8.0), ("resolution", [640,480]), ("shift", [1.,0.])):
            actual = copy.deepcopy(self.actual)
            actual["front"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                compare_camera_reference(actual, self.cameras)

    def test_invalid_matrix_shape_rejected(self):
        self.cameras["front"]["matrix_world"].pop()
        with self.assertRaises(ValueError): compare_camera_reference(self.actual, self.cameras)

    def test_nonfinite_reference_rejected(self):
        self.cameras["front"]["matrix_world"][0][0] = float("nan")
        with self.assertRaises(ValueError): compare_camera_reference(self.actual, self.cameras)

    def test_perspective_cannot_masquerade_as_existing_fixture(self):
        self.cameras["front"]["projection"] = "perspective"
        with self.assertRaises(ValueError): compare_camera_reference(self.actual, self.cameras)


class ArchitectureTests(unittest.TestCase):
    def test_capture_and_export_use_shared_scene_builder(self):
        render = ast.parse((ROOT / "src/render_scene.py").read_text())
        inspect = ast.parse((ROOT / "src/inspection_scene.py").read_text())
        for tree in (render, inspect):
            main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
            self.assertTrue(any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                                and n.func.id == "build_scene" for n in ast.walk(main)))

    def test_readback_audit_never_reapplies_ground_truth_state(self):
        tree = ast.parse((ROOT / "src/inspection_scene.py").read_text())
        audit = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "verify_loaded")
        calls = [n.func.id for n in ast.walk(audit)
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
        self.assertNotIn("set_actor", calls)
        self.assertNotIn("build_scene", calls)
        self.assertIn("audit_actor", calls)

    def test_no_training_or_runtime_animation_callbacks(self):
        text = (ROOT / "src/inspection_scene.py").read_text()
        for forbidden in ("import torch", "import torchvision", "frame_change_pre.append",
                          "frame_change_post.append", "driver_add("):
            self.assertNotIn(forbidden, text)


if __name__ == "__main__":
    unittest.main()
