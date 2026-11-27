"""Nearestness controls for copied mesh triangles; no fabricated render pass.

One regression contains the exact evaluated sphere/cylinder triangles and
camera ray captured from Blender 5.0.1 at Step29 frame 1. Other controls have
analytically known answers or use an independent Moller-Trumbore calculation.
"""

import copy
import math
from pathlib import Path
import random
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mesh_rays import MeshRayIndex


def index_of(triangles, names=None):
    vertices = [list(vertex) for triangle in triangles for vertex in triangle]
    polygons = [(3 * i, 3 * i + 1, 3 * i + 2) for i in range(len(triangles))]
    return MeshRayIndex(vertices, polygons, names or [f"object_{i}" for i in range(len(triangles))])


def triangle(z, offset_x=0.0):
    return [[offset_x - 1.0, -1.0, z], [offset_x + 1.0, -1.0, z], [offset_x, 1.0, z]]


def subtract(a, b):
    return tuple(x - y for x, y in zip(a, b))


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def moller_trumbore(origin, direction, vertices, maximum):
    """Independent reference, used away from ambiguous shared-edge cases."""
    length = math.sqrt(dot(direction, direction))
    direction = tuple(value / length for value in direction)
    a, b, c = vertices
    first, second = subtract(b, a), subtract(c, a)
    p = cross(direction, second)
    determinant = dot(first, p)
    if determinant == 0.0:
        return None
    displacement = subtract(origin, a)
    u = dot(displacement, p) / determinant
    q = cross(displacement, first)
    v = dot(direction, q) / determinant
    distance = dot(second, q) / determinant
    if u < 0.0 or v < 0.0 or u + v > 1.0 or not (0.0 <= distance < maximum):
        return None
    return distance


class MeshRayTests(unittest.TestCase):
    def test_nearest_is_independent_of_input_and_object_order(self):
        geometry = [triangle(2.0), triangle(7.0), triangle(4.0), triangle(8.0, 20.0)]
        for order in ([0, 1, 2, 3], [3, 2, 1, 0], [2, 0, 3, 1]):
            hit = index_of([geometry[i] for i in order]).ray_cast((0, 0, 10), (0, 0, -2), 10)
            self.assertEqual(hit, ((0.0, 0.0, 7.0), order.index(1), 3.0))

    def test_object_bounds_do_not_substitute_for_triangle_hits(self):
        # The first object's bounds surround the ray but its triangles miss.
        mesh = index_of([triangle(8.0, -3.0), triangle(8.0, 3.0), triangle(4.0)],
                        ["wide_box", "wide_box", "real_surface"])
        self.assertEqual(mesh.object_count, 2)
        self.assertEqual(mesh.triangle_count, 3)
        self.assertEqual(mesh.ray_cast([0, 0, 10], [0, 0, -1], 10), ((0.0, 0.0, 4.0), 2, 6.0))

    def test_shared_edge_vertex_and_two_sided_surface(self):
        square = [[[-1.0, -1.0, 4.0], [1.0, -1.0, 4.0], [1.0, 1.0, 4.0]],
                  [[-1.0, -1.0, 4.0], [1.0, 1.0, 4.0], [-1.0, 1.0, 4.0]]]
        for faces in (square, [list(reversed(face)) for face in square]):
            mesh = index_of(faces, ["square", "square"])
            for x, y in ((0.0, 0.0), (1.0, 1.0), (-1.0, -1.0)):
                hit = mesh.ray_cast([x, y, 10.0], [0.0, 0.0, -1.0], 10.0)
                self.assertIsNotNone(hit)
                self.assertEqual(hit[0], (x, y, 4.0))
                self.assertEqual(hit[2], 6.0)
            self.assertEqual(mesh.ray_cast([0, 0, 0], [0, 0, 1], 10)[2], 4.0)

    def test_degenerate_parallel_miss_and_half_open_endpoint(self):
        mesh = index_of([[[0, 0, 7]] * 3, triangle(0.0), triangle(-1.0)])
        self.assertIsNone(mesh.ray_cast([0, 0, 10], [0, 0, -1], 10))
        self.assertIsNone(mesh.ray_cast([0, 0, 10], [1, 0, 0], 10))
        self.assertIsNone(mesh.ray_cast([5, 0, 10], [0, 0, -1], 20))
        self.assertEqual(index_of([triangle(10.0)]).ray_cast([0, 0, 10], [0, 0, -1], 1)[2], 0.0)
        self.assertIsNone(MeshRayIndex([], [], []).ray_cast([0, 0, 10], [0, 0, -1], 10))

    def test_captured_step29_shoulder_entry_precedes_internal_endpoint_cap(self):
        # Exact copied evaluated world triangle, dancer_003 shoulder sphere,
        # and the later cap incorrectly selected by the native float32 BVH.
        sphere_entry = [[-1.8025000095367432, 1.138971209526062, 1.4600000381469727],
                        [-1.7799999713897705, 1.1415746212005615, 1.4772207736968994],
                        [-1.7799999713897705, 1.1449999809265137, 1.4600000381469727]]
        internal_cap = [[-1.7790226936340332, 1.1389710903167725, 1.4824788570404053],
                        [-1.7819546461105347, 1.100000023841858, 1.415042519569397],
                        [-1.7790225744247437, 1.0610288381576538, 1.4824788570404053]]
        origin = [-1.78000061212373, 6.953846202099713, 2.630768333062811]
        direction = [1.0253715214523151e-7, -0.9805807049201054, -0.19611598899217422]
        depth = 5.9697750248682135
        mesh = index_of([internal_cap, sphere_entry], ["shoulder_cylinder", "shoulder_sphere"])
        hit = mesh.ray_cast(origin, direction, depth)
        self.assertEqual(hit[1], 1)
        self.assertAlmostEqual(hit[2], 5.925639654713764, delta=1e-12)
        self.assertGreater(depth - hit[2], 0.044)
        self.assertAlmostEqual(hit[2], moller_trumbore(origin, direction, sphere_entry, depth), delta=1e-12)
        self.assertIsNone(index_of([internal_cap]).ray_cast(origin, direction, depth))
        self.assertIsNone(moller_trumbore(origin, direction, internal_cap, depth))

    def test_tiny_nonzero_direction_can_enter_an_object_box(self):
        # Replacing this direction component with zero wrongly rejects the box.
        target = [1e-8, 0.0, 4.0]
        vertices = [[0.0, -1.0, 4.0], [1.0, -1.0, 4.0], [0.0, 1.0, 4.0]]
        origin = [-5.9e-7, 0.0, 10.0]
        direction = subtract(target, origin)
        hit = index_of([vertices]).ray_cast(origin, direction, 10.0)
        self.assertIsNotNone(hit)
        self.assertLess(math.dist(hit[0], target), 1e-14)

    def test_rotated_shared_edge_survives_object_bounds(self):
        # A transformed float32 cube face whose shared edge was missed by
        # separate double-precision 3D plane/inside tests on both triangles.
        # Test separate object boxes too: acceleration must preserve the hit.
        vertices = [[-1.4787166118621826, -1.8021109104156494, 0.523474931716919],
                    [-1.389869213104248, -1.8857892751693726, 0.550897479057312],
                    [-1.407140851020813, -1.7561752796173096, 0.4317430257797241],
                    [-1.3182933330535889, -1.8398536443710327, 0.4591655433177948]]
        origin = [1.4461420980426922, 2.6625539067614454, 4.956088599082669]
        direction = [-0.4100419268741483, -0.6462797565384031, -0.643574466937586]
        for names in (["cube", "cube"], ["first", "second"]):
            mesh = MeshRayIndex(vertices, [(0, 1, 3), (0, 3, 2)], names)
            hit = mesh.ray_cast(origin, direction, 7.0)
            self.assertIsNotNone(hit)
            self.assertAlmostEqual(hit[2], 6.9374541578858295, delta=1e-12)

    def test_independent_moller_reference_for_seeded_interior_rays(self):
        rng = random.Random(29)
        for _ in range(80):
            origin = [rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(5, 10)]
            direction = [rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2), -1.0]
            unit = [value / math.hypot(*direction) for value in direction]
            distances = [rng.uniform(0.5, 2.0), rng.uniform(2.5, 4.0)]
            faces = []
            for distance in distances:
                point = [origin[i] + distance * unit[i] for i in range(3)]
                faces.append([[point[0] - 0.3, point[1] - 0.3, point[2]],
                              [point[0] + 0.3, point[1] - 0.3, point[2]],
                              [point[0], point[1] + 0.3, point[2]]])
            faces.reverse()
            reference = [moller_trumbore(origin, direction, face, 20.0) for face in faces]
            hit = index_of(faces).ray_cast(origin, direction, 20.0)
            self.assertEqual(hit[1], 1)
            self.assertAlmostEqual(hit[2], min(reference), delta=1e-12)

    def test_input_geometry_is_copied_and_query_has_no_mutation(self):
        vertices, polygons, names = triangle(4), [[0, 1, 2]], ["surface"]
        mesh = MeshRayIndex(vertices, polygons, names)
        vertices[0][2] = 100
        polygons[0][0] = 99
        names[0] = "changed"
        origin, direction = [0, 0, 10], [0, 0, -1]
        before = copy.deepcopy((origin, direction))
        self.assertEqual(mesh.ray_cast(origin, direction, 10), ((0.0, 0.0, 4.0), 0, 6.0))
        self.assertEqual((origin, direction), before)

    def test_invalid_geometry_and_ray_inputs_fail_explicitly(self):
        cases = [
            ([[0, 0, math.nan]], [], []),
            ([[0, 0, 0]], [[0, 0]], ["a"]),
            ([[0, 0, 0]], [[0, 0, 1]], ["a"]),
            ([[0, 0, 0]], [[0, 0, True]], ["a"]),
            ([[0, 0, 0]], [[0, 0, 0]], []),
            ([[0, 0, 0]], [[0, 0, 0]], [""]),
        ]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(ValueError):
                MeshRayIndex(*args)
        mesh = index_of([triangle(4)])
        for origin, direction, maximum in (([0, 0], [0, 0, -1], 10),
                                           ([0, 0, math.inf], [0, 0, -1], 10),
                                           ([0, 0, 10], [0, 0, 0], 10),
                                           ([0, 0, 10], [0, 0, math.nan], 10),
                                           ([0, 0, 10], [0, 0, -1], 0),
                                           ([0, 0, 10], [0, 0, -1], math.inf)):
            with self.subTest(origin=origin, direction=direction, maximum=maximum), self.assertRaises(ValueError):
                mesh.ray_cast(origin, direction, maximum)


if __name__ == "__main__":
    unittest.main()
