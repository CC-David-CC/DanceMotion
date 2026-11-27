"""Geometry of camera-to-joint surface rays, without Blender or a body rig.

A joint center is usually enclosed by its own body surface. A first owner is
therefore not anatomical landmark visibility, an RGB observation, or a learned
identity prediction. The renderer records nearest-hit/no-hit evidence; this
module rechecks the geometry and ownership of a supplied witness using the
same canonical triangle predicate as the renderer's mesh query.
"""

import copy
import math

from camera_geometry import project_orthographic

WITNESS_TOLERANCE_M = 1e-5
PARALLEL_COSINE_TOLERANCE = 1e-12
CLASSIFICATIONS = ("target_owner", "other_actor", "environment", "no_hit", "out_of_frame", "behind_camera")
SURFACE_RAY_SEMANTICS = {
    "schema": "dancemotion.first_surface.v2",
    "quantity": "First opaque evaluated render-mesh surface on the camera-plane-to-joint-center segment",
    "classes": list(CLASSIFICATIONS),
    "ray": "Through the joint center, parallel to normalized camera-local negative Z, originating on the camera plane",
    "segment": "0 <= distance_m < distance_to_joint_center_m; the joint-center endpoint is excluded",
    "image_bounds": "0 <= u < width and 0 <= v < height; behind-camera classification takes precedence",
    "geometry": "World-space triangles of actually evaluated, currently present actor meshes and Ground; both face sides",
    "camera_clipping": "Near/far clipping planes are not applied to this geometric diagnostic",
    "witness_tolerance_m": WITNESS_TOLERANCE_M,
    "witness_tolerance_scope": "Recorded position and distance agreement only; triangles and ray endpoints are not expanded",
    "parallel_cosine_tolerance": PARALLEL_COSINE_TOLERANCE,
    "intersection_method": "Double-precision ray-aligned shear and shared edge functions",
    "candidate_search": "Conservative object world bounds; all surviving triangles use the canonical intersection predicate",
    "nearestness_evidence": "Recorded renderer mesh-query result; CPU witness validation shares its predicate and does not certify absence of an earlier unseen triangle",
    "interpretation": "Surface ownership before an internal joint center; not anatomical landmark visibility or RGB detection",
}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _number(value, context):
    _require(isinstance(value, (int, float)) and not isinstance(value, bool), context + ": expected a finite number")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    _require(finite, context + ": expected a finite number")
    return float(value)


def _vector(value, context):
    _require(isinstance(value, (list, tuple)) and len(value) == 3, context + ": expected three components")
    return tuple(_number(x, context) for x in value)


def _dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b))


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _unit(vector, context):
    length = math.hypot(*vector)
    _require(math.isfinite(length) and length > 0, context + ": zero or invalid direction")
    return tuple(x / length for x in vector)


def orthographic_segment(point, camera):
    """Return a query segment or a terminal behind-camera/out-of-frame class.

Projection uses the established camera helper. The normalized camera Z axis
defines the plane and direction; constructing the origin from the target
keeps the segment through that target despite stored-matrix float roundoff.
"""
    point = _vector(point, "Joint center")
    _require(isinstance(camera, dict) and camera.get("projection") == "orthographic", "Expected an orthographic camera")
    size = camera.get("resolution")
    _require(isinstance(size, list) and len(size) == 2
             and all(type(x) is int and x > 0 for x in size) and size[0] >= size[1],
             "Expected positive landscape resolution")
    _require(_number(camera.get("ortho_scale"), "Camera scale") > 0, "Camera scale must be positive")
    _require(camera.get("sensor_fit") == "HORIZONTAL" and camera.get("shift") == [0.0, 0.0]
             and camera.get("pixel_aspect") == [1.0, 1.0] and camera.get("resolution_percentage") == 100,
             "Surface-ray camera profile must be horizontal, unshifted and square-pixel")
    matrix = camera.get("matrix_world")
    _require(isinstance(matrix, list) and len(matrix) == 4
             and all(isinstance(row, (list, tuple)) and len(row) == 4 for row in matrix),
             "Expected camera 4x4 matrix")
    matrix = [tuple(_number(x, "Camera matrix") for x in row) for row in matrix]
    _require(math.dist(matrix[3], (0.0, 0.0, 0.0, 1.0)) <= 1e-10, "Invalid homogeneous camera row")
    axes = [tuple(matrix[i][j] for i in range(3)) for j in range(3)]
    _require(all(abs(_dot(axes[i], axes[j]) - (1.0 if i == j else 0.0)) <= 1e-5
                 for i in range(3) for j in range(3)), "Camera basis must be rigid")
    _require(abs(_dot(_cross(axes[0], axes[1]), axes[2]) - 1.0) <= 1e-5, "Camera basis must be right-handed")
    normal = _unit(axes[2], "Camera Z axis")
    center = tuple(matrix[i][3] for i in range(3))
    distance = -_dot(normal, _sub(point, center))
    if distance <= 0:
        return {"classification": "behind_camera"}
    u, v = project_orthographic(point, camera)
    if not (0 <= u < size[0] and 0 <= v < size[1]):
        return {"classification": "out_of_frame"}
    direction = tuple(-x for x in normal)
    origin = tuple(point[i] - distance * direction[i] for i in range(3))
    _require(all(math.isfinite(x) for x in origin) and math.isfinite(distance), "Surface-ray arithmetic overflow")
    return {"classification": "query", "origin_world": list(origin), "direction_world": list(direction),
            "max_distance_m": distance}


def ray_triangle_distance(origin, direction, triangle, maximum_distance):
    """Two-sided watertight ray/triangle test on a half-open segment.

    Translate and shear every vertex into the same ray-aligned 2D coordinates.
    Adjacent triangles therefore evaluate their shared edge with the same
    arithmetic and opposite signs. Testing a separately reconstructed 3D
    intersection against each face can instead leave floating-point cracks.

    Edges and vertices belong to the triangle; no geometric edge padding is
    applied. The ray origin is included, the maximum-distance endpoint is
    excluded. Returns distance in meters, or None. This is floating-point
    geometry, not an exact-arithmetic intersection certificate.
    """
    origin = _vector(origin, "Ray origin")
    direction = _unit(_vector(direction, "Ray direction"), "Ray direction")
    maximum_distance = _number(maximum_distance, "Ray maximum distance")
    _require(maximum_distance > 0, "Invalid ray distance")
    _require(isinstance(triangle, (tuple, list)) and len(triangle) == 3, "Expected a triangle")
    a, b, c = [_vector(vertex, "Triangle vertex") for vertex in triangle]
    normal = _cross(_sub(b, a), _sub(c, a))
    length = math.hypot(*normal)
    _require(math.isfinite(length), "Triangle arithmetic overflow")
    if length == 0:
        return None
    normal = tuple(x / length for x in normal)
    denominator = _dot(normal, direction)
    if abs(denominator) <= PARALLEL_COSINE_TOLERANCE:
        return None

    # Choose the dominant direction axis so the two shear ratios have
    # magnitude at most one. Identical world vertices project identically
    # irrespective of the triangle in which they occur.
    kz = max(range(3), key=lambda axis: abs(direction[axis]))
    kx, ky = (kz + 1) % 3, (kz + 2) % 3
    if direction[kz] < 0:
        kx, ky = ky, kx
    sx, sy = direction[kx] / direction[kz], direction[ky] / direction[kz]
    projected = []
    for vertex in (a, b, c):
        relative = _sub(vertex, origin)
        projected.append((relative[kx] - sx * relative[kz],
                          relative[ky] - sy * relative[kz],
                          relative[kz] / direction[kz]))
    _require(all(math.isfinite(x) for vertex in projected for x in vertex),
             "Ray projection arithmetic overflow")
    pa, pb, pc = projected
    # Do not form edge differences relative to a triangle-specific vertex:
    # that would discard the shared-edge arithmetic that prevents cracks.
    weights = (pb[0] * pc[1] - pb[1] * pc[0],
               pc[0] * pa[1] - pc[1] * pa[0],
               pa[0] * pb[1] - pa[1] * pb[0])
    _require(all(math.isfinite(value) for value in weights), "Ray edge arithmetic overflow")
    if min(weights) < 0 < max(weights):
        return None
    determinant = math.fsum(weights)
    if determinant == 0:
        return None
    distance = math.fsum(weight * vertex[2] for weight, vertex in zip(weights, projected)) / determinant
    _require(math.isfinite(distance), "Ray intersection arithmetic overflow")
    if not (0 <= distance < maximum_distance):
        return None
    return distance


def _validate_registry(object_owners):
    _require(isinstance(object_owners, dict), "Expected object-owner registry")
    _require(all(isinstance(name, str) and name and (owner is None or isinstance(owner, str) and owner)
                 for name, owner in object_owners.items()), "Malformed object-owner registry")


def validate_surface_ray(record, point, camera, target_owner, object_owners):
    """Check one recorded result/witness; return its classification.

Registry/mesh provenance and nearestness remain separate renderer evidence.
The caller may additionally check each witness triangle against its named
canonical primitive. A no-hit record cannot prove a missing intersection.
"""
    _require(isinstance(target_owner, str) and target_owner, "Target owner must be nonempty")
    _validate_registry(object_owners)
    _require(isinstance(record, dict) and set(record) == {"classification", "hit"}, "Surface-ray record fields differ")
    classification = record["classification"]
    _require(classification in CLASSIFICATIONS, "Unknown surface-ray classification")
    segment = orthographic_segment(point, camera)
    if segment["classification"] != "query":
        _require(classification == segment["classification"] and record["hit"] is None,
                 "Out-of-frame/behind-camera record contradicts its segment")
        return classification
    if classification == "no_hit":
        _require(record["hit"] is None, "No-hit record must not contain a witness")
        return classification
    _require(classification in ("target_owner", "other_actor", "environment"), "In-frame segment has an invalid result")
    hit = record["hit"]
    _require(isinstance(hit, dict) and set(hit) == {
        "triangle_world", "position_world", "distance_m", "owner_id", "object_name"}, "Hit witness fields differ")
    name = hit["object_name"]
    _require(isinstance(name, str) and name in object_owners, "Hit object is not registered")
    owner = object_owners[name]
    _require(hit["owner_id"] == owner, "Hit owner differs from the object registry")
    expected = "environment" if owner is None else "target_owner" if owner == target_owner else "other_actor"
    _require(classification == expected, "Hit owner and classification disagree")
    distance = _number(hit["distance_m"], "Hit distance")
    _require(0 <= distance < segment["max_distance_m"], "Hit lies outside the camera-to-center segment")
    position = _vector(hit["position_world"], "Hit position")
    origin, direction = segment["origin_world"], segment["direction_world"]
    on_ray = tuple(origin[i] + distance * direction[i] for i in range(3))
    _require(math.dist(position, on_ray) <= WITNESS_TOLERANCE_M, "Hit position is not on its declared ray")
    checked_distance = ray_triangle_distance(origin, direction, hit["triangle_world"],
                                             segment["max_distance_m"])
    _require(checked_distance is not None, "Witness triangle does not intersect the ray segment")
    _require(abs(checked_distance - distance) <= WITNESS_TOLERANCE_M,
             "Witness triangle intersection disagrees with recorded hit distance")
    return classification


def make_surface_ray(point, camera, target_owner, hit, object_owners):
    """Package a renderer's nearest hit, then check its witness immediately."""
    segment = orthographic_segment(point, camera)
    if segment["classification"] != "query":
        _require(hit is None, "A non-query segment cannot carry a hit")
        classification = segment["classification"]
    elif hit is None:
        classification = "no_hit"
    else:
        owner = hit.get("owner_id")
        classification = "environment" if owner is None else "target_owner" if owner == target_owner else "other_actor"
    record = {"classification": classification, "hit": copy.deepcopy(hit)}
    validate_surface_ray(record, point, camera, target_owner, object_owners)
    return record
