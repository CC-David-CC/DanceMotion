"""Analytic ray/triangle controls and adversarial witness-contract tests.

These exercise the pure geometry contract. Native Blender nearest-hit/index
behavior is checked separately by render_scene.check_bvh_contract at runtime.
"""

import copy
import itertools
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from first_surface import (
    CLASSIFICATIONS, SURFACE_RAY_SEMANTICS, make_surface_ray, orthographic_segment,
    ray_triangle_distance, validate_surface_ray,
)


def camera():
    return {"projection": "orthographic", "resolution": [800, 600], "ortho_scale": 4.0,
            "matrix_world": [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0],
                             [0.0, 0.0, 1.0, 10.0], [0.0, 0.0, 0.0, 1.0]],
            "sensor_fit": "HORIZONTAL", "shift": [0.0, 0.0],
            "pixel_aspect": [1.0, 1.0], "resolution_percentage": 100}


def triangle(z):
    return [[-1.0, -1.0, z], [1.0, -1.0, z], [0.0, 1.0, z]]


def witness(z=4.0, owner="a", name="a.body"):
    return {"triangle_world": triangle(z), "position_world": [0.0, 0.0, z],
            "distance_m": 10.0 - z, "owner_id": owner, "object_name": name}


class FirstSurfaceTests(unittest.TestCase):
    def setUp(self):
        self.camera = camera()
        self.target = [0.0, 0.0, 0.0]
        self.owners = {"a.body": "a", "b.body": "b", "Ground": None}

    def test_camera_plane_segment_and_rotated_camera(self):
        query = orthographic_segment(self.target, self.camera)
        self.assertEqual(query, {"classification": "query", "origin_world": [0.0, 0.0, 10.0],
                                 "direction_world": [-0.0, -0.0, -1.0], "max_distance_m": 10.0})
        rotated = copy.deepcopy(self.camera)
        rotated["matrix_world"] = [[0.0, 0.0, 1.0, 10.0], [0.0, 1.0, 0.0, 0.0],
                                   [-1.0, 0.0, 0.0, 2.0], [0.0, 0.0, 0.0, 1.0]]
        query = orthographic_segment([0.0, 0.0, 1.0], rotated)
        self.assertEqual(query["origin_world"], [10.0, 0.0, 1.0])
        self.assertEqual(query["direction_world"], [-1.0, -0.0, -0.0])
        self.assertEqual(query["max_distance_m"], 10.0)

    def test_nearest_analytic_triangles_are_order_independent(self):
        segment = orthographic_segment(self.target, self.camera)
        surfaces = [witness(2.0), witness(6.0, "b", "b.body")]
        for ordered in (surfaces, list(reversed(surfaces))):
            hits = [(ray_triangle_distance(segment["origin_world"], segment["direction_world"],
                                            item["triangle_world"], segment["max_distance_m"]), item)
                    for item in ordered]
            distance, item = min((d, item) for d, item in hits if d is not None)
            self.assertEqual(distance, 4.0)
            self.assertEqual(item["owner_id"], "b")
            record = make_surface_ray(self.target, self.camera, "a", item, self.owners)
            self.assertEqual(record["classification"], "other_actor")
        record = make_surface_ray(self.target, self.camera, "a", surfaces[0], self.owners)
        self.assertEqual(record["classification"], "target_owner")

    def test_triangle_intersection_is_two_sided_and_half_open(self):
        origin, direction = (0.0, 0.0, 10.0), (0.0, 0.0, -1.0)
        for vertices in (triangle(4.0), list(reversed(triangle(4.0)))):
            self.assertEqual(ray_triangle_distance(origin, direction, vertices, 10.0), 6.0)
        self.assertIsNone(ray_triangle_distance(origin, direction, triangle(0.0), 10.0))
        self.assertIsNone(ray_triangle_distance(origin, direction, triangle(-1.0), 10.0))
        self.assertIsNone(ray_triangle_distance(origin, direction, triangle(11.0), 10.0))
        self.assertIsNone(ray_triangle_distance(origin, (1.0, 0.0, 0.0), triangle(4.0), 10.0))
        self.assertIsNone(ray_triangle_distance((4.0, 0.0, 10.0), direction, triangle(4.0), 10.0))
        self.assertIsNone(ray_triangle_distance(origin, direction, [[0.0, 0.0, 4.0]] * 3, 10.0))

    def test_quantized_rotated_cube_has_no_shared_edge_crack(self):
        # Reproduces a double-precision crack in the former plane-then-edge
        # test: both front faces returned None although the target lies inside
        # this closed cube. Coordinates are float32-quantized rotated vertices,
        # matching the representation of evaluated Blender world geometry.
        origin = (1.4461420980426922, 2.6625539067614454, 4.956088599082669)
        direction = (-0.4100419268741483, -0.6462797565384031, -0.643574466937586)
        vertices = [
            (-1.4787166118621826, -1.8021109104156494, 0.523474931716919),
            (-1.389869213104248, -1.8857892751693726, 0.550897479057312),
            (-1.407140851020813, -1.7561752796173096, 0.4317430257797241),
            (-1.3182933330535889, -1.8398536443710327, 0.4591655433177948),
            (-1.5300095081329346, -1.8829551935195923, 0.44296911358833313),
            (-1.4411619901657104, -1.9666334390640259, 0.4703916311264038),
            (-1.4584336280822754, -1.8370195627212524, 0.3512372076511383),
            (-1.3695861101150513, -1.920697808265686, 0.378659725189209),
        ]
        faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5),
                 (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6),
                 (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
        for order in itertools.permutations(range(3)):
            with self.subTest(vertex_order=order):
                hits = [ray_triangle_distance(origin, direction,
                                               [vertices[face[i]] for i in order], 7.0)
                        for face in faces]
                first = min(value for value in hits if value is not None)
                self.assertAlmostEqual(first, 6.9374541578858295, places=12)
                self.assertTrue(any(value is not None for value in hits[:2]))

    def test_edges_vertices_and_small_outside_offsets(self):
        vertices = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)]
        for order in itertools.permutations(range(3)):
            triangle = [vertices[i] for i in order]
            for x, y in ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.5, 0.5), (0.0, 0.5)):
                with self.subTest(order=order, point=(x, y)):
                    self.assertEqual(ray_triangle_distance((x, y, 1.0), (0.0, 0.0, -3.0), triangle, 2.0), 1.0)
            for x, y in ((-1e-12, 0.5), (0.5, -1e-12), (0.5, 0.5 + 1e-12)):
                with self.subTest(order=order, outside=(x, y)):
                    self.assertIsNone(ray_triangle_distance((x, y, 1.0), (0.0, 0.0, -1.0), triangle, 2.0))
        self.assertEqual(ray_triangle_distance((0.2, 0.2, 0.0), (0.0, 0.0, -1.0), vertices, 2.0), 0.0)
        self.assertIsNone(ray_triangle_distance((0.2, 0.2, 0.0), (1.0, 0.0, 0.0), vertices, 2.0))
        self.assertIsNone(ray_triangle_distance((0.0, 0.0, 1.0), (0.0, 0.0, -1.0),
                                               [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)], 2.0))

    def test_rotations_translations_scales_and_both_ray_directions(self):
        # Orthonormal columns with mixed coordinates exercise all three choices
        # of dominant ray axis, either sign, and metre scales independently of
        # any camera or source motion implementation.
        axes = ((0.6, 0.8, 0.0), (-0.48, 0.36, 0.8), (0.64, -0.48, 0.6))
        for scale, permutation, sign in itertools.product(
                (1e-6, 1.0, 1e6), ((0, 1, 2), (1, 2, 0), (2, 0, 1)), (-1.0, 1.0)):
            offset = (3.25 * scale, -4.75 * scale, 1.125 * scale)
            def transform(point):
                rotated = [sum(axes[k][d] * point[k] for k in range(3)) for d in range(3)]
                return tuple(offset[d] + scale * rotated[permutation[d]] for d in range(3))
            triangle = [transform(point) for point in ((-1.0, -1.0, 0.0), (1.0, -1.0, 0.0), (0.0, 1.0, 0.0))]
            origin = transform((0.1, 0.1, sign * 2.0))
            direction = tuple(-sign * axes[2][permutation[d]] for d in range(3))
            with self.subTest(scale=scale, permutation=permutation, sign=sign):
                distance = ray_triangle_distance(origin, direction, triangle, 3.0 * scale)
                self.assertIsNotNone(distance)
                self.assertTrue(math.isclose(distance, 2.0 * scale, rel_tol=2e-14))
                self.assertIsNone(ray_triangle_distance(origin, direction, triangle, scale))

    def test_environment_and_no_hit_have_distinct_meanings(self):
        record = make_surface_ray([0.0, 0.0, -1.0], self.camera, "a", witness(0.0, None, "Ground"), self.owners)
        self.assertEqual(record["classification"], "environment")
        record = make_surface_ray(self.target, self.camera, "a", None, self.owners)
        self.assertEqual(record, {"classification": "no_hit", "hit": None})
        self.assertEqual(validate_surface_ray(record, self.target, self.camera, "a", self.owners), "no_hit")
        self.assertIn("does not certify", SURFACE_RAY_SEMANTICS["nearestness_evidence"])

    def test_image_edges_and_behind_camera_precedence(self):
        for target, expected in (([-2.0, 0.0, 0.0], "no_hit"), ([2.0, 0.0, 0.0], "out_of_frame"),
                                 ([0.0, 1.5, 0.0], "no_hit"), ([0.0, -1.5, 0.0], "out_of_frame"),
                                 ([0.0, 0.0, 10.0], "behind_camera"), ([5.0, 0.0, 11.0], "behind_camera")):
            with self.subTest(target=target):
                record = make_surface_ray(target, self.camera, "a", None, self.owners)
                self.assertEqual(record["classification"], expected)
                self.assertIsNone(record["hit"])

    def test_registry_prevents_absent_or_falsely_attributed_owner(self):
        record = make_surface_ray(self.target, self.camera, "a", witness(6.0, "b", "b.body"), self.owners)
        with self.assertRaisesRegex(ValueError, "not registered"):
            validate_surface_ray(record, self.target, self.camera, "a", {"a.body": "a", "Ground": None})
        changed = copy.deepcopy(record)
        changed["hit"]["owner_id"] = "a"
        with self.assertRaisesRegex(ValueError, "owner differs"):
            validate_surface_ray(changed, self.target, self.camera, "a", self.owners)
        changed = copy.deepcopy(record)
        changed["classification"] = "target_owner"
        with self.assertRaisesRegex(ValueError, "classification disagree"):
            validate_surface_ray(changed, self.target, self.camera, "a", self.owners)

    def test_corrupt_witnesses_are_rejected(self):
        good = make_surface_ray(self.target, self.camera, "a", witness(), self.owners)
        mutations = [
            ("not on its declared ray", lambda r: r["hit"]["position_world"].__setitem__(0, 0.001)),
            ("not on its declared ray", lambda r: r["hit"].update(distance_m=5.9)),
            ("disagrees with recorded hit distance", lambda r: r["hit"].update(triangle_world=triangle(4.01))),
            ("does not intersect", lambda r: r["hit"].update(triangle_world=[[x + 5.0, y, z] for x, y, z in triangle(4.0)])),
            ("outside the camera-to-center", lambda r: r["hit"].update(distance_m=10.0)),
            ("finite number", lambda r: r["hit"].update(distance_m=float("nan"))),
            ("finite number", lambda r: r["hit"]["triangle_world"][0].__setitem__(0, float("inf"))),
            ("fields differ", lambda r: r["hit"].update(unknown=True)),
            ("not registered", lambda r: r["hit"].update(object_name="missing.body")),
        ]
        for text, mutate in mutations:
            with self.subTest(error=text):
                bad = copy.deepcopy(good)
                mutate(bad)
                with self.assertRaisesRegex(ValueError, text):
                    validate_surface_ray(bad, self.target, self.camera, "a", self.owners)
        self.assertEqual(good["hit"]["position_world"], [0.0, 0.0, 4.0])

    def test_terminal_results_cannot_hide_a_hit(self):
        with self.assertRaisesRegex(ValueError, "cannot carry a hit"):
            make_surface_ray([3.0, 0.0, 0.0], self.camera, "a", witness(), self.owners)
        good = make_surface_ray(self.target, self.camera, "a", witness(), self.owners)
        good["classification"] = "no_hit"
        with self.assertRaisesRegex(ValueError, "must not contain"):
            validate_surface_ray(good, self.target, self.camera, "a", self.owners)
        with self.assertRaisesRegex(ValueError, "invalid result"):
            validate_surface_ray({"classification": "out_of_frame", "hit": None}, self.target,
                                 self.camera, "a", self.owners)

    def test_invalid_camera_and_nonfinite_target_are_rejected(self):
        for field, value in (("shift", [0.1, 0.0]), ("resolution", [600, 800]), ("ortho_scale", float("nan"))):
            with self.subTest(field=field):
                changed = copy.deepcopy(self.camera)
                changed[field] = value
                with self.assertRaises(ValueError):
                    orthographic_segment(self.target, changed)
        with self.assertRaises(ValueError):
            orthographic_segment([0.0, float("nan"), 0.0], self.camera)
        self.assertEqual(set(CLASSIFICATIONS), {"target_owner", "other_actor", "environment", "no_hit", "out_of_frame", "behind_camera"})


if __name__ == "__main__":
    unittest.main()
