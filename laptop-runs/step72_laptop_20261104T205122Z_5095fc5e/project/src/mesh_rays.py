"""Nearest ray hits on copied evaluated world triangles, without Blender.

Object bounds are an acceleration step only. Every surviving triangle uses
the shared double-precision ray/triangle predicate and its half-open segment;
there is no expanded mesh, displaced ray, or native ray-casting fallback.
"""

import math

from first_surface import ray_triangle_distance


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _number(value, context):
    _require(isinstance(value, (int, float)) and not isinstance(value, bool),
             context + ": expected a finite number")
    try:
        result = float(value)
    except (OverflowError, ValueError):
        raise ValueError(context + ": expected a finite number") from None
    _require(math.isfinite(result), context + ": expected a finite number")
    return result


def _vector(value, context):
    _require(isinstance(value, (tuple, list)) and len(value) == 3,
             context + ": expected three components")
    return tuple(_number(component, context) for component in value)


def _box_entry(origin, direction, lower, upper, maximum_distance):
    """Conservative closed AABB entry, used only to discard impossible hits.

Each subtraction and division is rounded outward by one representable double.
This preserves boundary candidates without adding a distance tolerance to the
mesh intersection. A tiny nonzero direction remains nonzero: it must not be
treated as parallel merely because it is smaller than an arbitrary epsilon.
"""
    entry, exit_distance = 0.0, maximum_distance
    for start, component, low, high in zip(origin, direction, lower, upper):
        if component == 0.0:
            if start < low or start > high:
                return None
            continue
        low_delta = math.nextafter(low - start, -math.inf)
        high_delta = math.nextafter(high - start, math.inf)
        if component > 0.0:
            near, far = low_delta / component, high_delta / component
        else:
            near, far = high_delta / component, low_delta / component
        near = math.nextafter(near, -math.inf)
        far = math.nextafter(far, math.inf)
        entry = max(entry, near)
        exit_distance = min(exit_distance, far)
        if entry > exit_distance:
            return None
    return entry


class MeshRayIndex:
    """Group actual triangles by object and return their nearest segment hit.

``polygons`` contains triangles indexing ``vertices``; ``object_names`` is a
parallel sequence of nonempty names. All geometry is copied on construction.
``ray_cast(origin, direction, maximum_distance)`` returns either ``None`` or
``(position_world, original_triangle_index, distance_m)``. Distances are in
meters along the normalized direction. Exactly equal distances select the
lower original triangle index, making the tie rule explicit and repeatable.
"""

    def __init__(self, vertices, polygons, object_names):
        _require(isinstance(vertices, (list, tuple)), "Expected a vertex sequence")
        _require(isinstance(polygons, (list, tuple)), "Expected a triangle sequence")
        _require(isinstance(object_names, (list, tuple)) and len(object_names) == len(polygons),
                 "Expected one object name per triangle")
        points = tuple(_vector(vertex, "Mesh vertex") for vertex in vertices)
        triangles, groups = [], {}
        for index, (polygon, name) in enumerate(zip(polygons, object_names)):
            _require(isinstance(polygon, (tuple, list)) and len(polygon) == 3,
                     "Mesh polygons must be triangles")
            _require(all(type(vertex_index) is int and 0 <= vertex_index < len(points)
                         for vertex_index in polygon), "Triangle vertex index is out of range")
            _require(isinstance(name, str) and name, "Object names must be nonempty strings")
            triangles.append(tuple(points[vertex_index] for vertex_index in polygon))
            groups.setdefault(name, []).append(index)
        self._triangles = tuple(triangles)
        self._objects = []
        for indices in groups.values():
            referenced = [vertex for index in indices for vertex in self._triangles[index]]
            lower = tuple(min(vertex[axis] for vertex in referenced) for axis in range(3))
            upper = tuple(max(vertex[axis] for vertex in referenced) for axis in range(3))
            self._objects.append((lower, upper, tuple(indices)))
        self._objects = tuple(self._objects)
        self.triangle_count = len(self._triangles)
        self.object_count = len(self._objects)

    def ray_cast(self, origin, direction, maximum_distance):
        origin = _vector(origin, "Ray origin")
        direction = _vector(direction, "Ray direction")
        length = math.hypot(*direction)
        _require(math.isfinite(length) and length > 0.0, "Ray direction must be nonzero and finite")
        unit_direction = tuple(component / length for component in direction)
        maximum_distance = _number(maximum_distance, "Ray maximum distance")
        _require(maximum_distance > 0.0, "Ray maximum distance must be positive")
        candidates = []
        for lower, upper, indices in self._objects:
            entry = _box_entry(origin, unit_direction, lower, upper, maximum_distance)
            if entry is not None:
                candidates.append((entry, indices))
        candidates.sort(key=lambda candidate: (candidate[0], candidate[1][0]))
        nearest = None
        for entry, indices in candidates:
            if nearest is not None and entry > nearest[0]:
                break
            for index in indices:
                # Pass the original direction: the shared predicate applies
                # the same normalization as the bounds and returned position.
                distance = ray_triangle_distance(origin, direction, self._triangles[index],
                                                 maximum_distance)
                if distance is not None and (nearest is None or (distance, index) < nearest):
                    nearest = (distance, index)
        if nearest is None:
            return None
        distance, index = nearest
        position = tuple(origin[axis] + distance * unit_direction[axis] for axis in range(3))
        _require(all(math.isfinite(component) for component in position), "Hit position overflow")
        return position, index, distance
