"""Stable transforms for the renderer's unit-cylinder body primitives.

Input is canonical double-precision endpoints in metres. Output is one
(location, wxyz quaternion, scale) tuple, rounded only when assigned to Blender.
Local +Z runs from start to end. Away from a vertical segment, local +Y points
along the projection of world +Z onto the plane perpendicular to the segment,
matching the intended Z-track/Y-up convention. Roll is geometrically undefined
on an exactly vertical segment; there we explicitly use world +X as local +X.
This renderer roll convention is NOT an anatomical axial-rotation estimate.

No acos of a float32 dot product, magnitude-dependent near-axis snap, frame
special case, alternate animation representation, or Blender dependency.
"""
from __future__ import annotations
import math


def _vector3(values, label):
    if not isinstance(values, (tuple, list)) or len(values) != 3:
        raise ValueError(f'{label} must have three components')
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in values):
        raise ValueError(f'{label} must contain finite real numbers')
    try:
        result = tuple(float(v) for v in values)
    except (ValueError, OverflowError) as error:
        raise ValueError(f'{label} must contain finite real numbers') from error
    if not all(math.isfinite(v) for v in result):
        raise ValueError(f'{label} must contain finite real numbers')
    return result


def _basis_quaternion(x, y, z):
    """Convert an orthonormal right-handed basis using its largest component.

    Columns x/y/z are local axes expressed in world coordinates. Selecting the
    largest of the four squared quaternion components avoids division by a
    small component at identity and half-turn rotations alike.
    """
    m00, m01, m02 = x[0], y[0], z[0]
    m10, m11, m12 = x[1], y[1], z[1]
    m20, m21, m22 = x[2], y[2], z[2]
    four_squares = (1+m00+m11+m22, 1+m00-m11-m22,
                    1-m00+m11-m22, 1-m00-m11+m22)
    index = max(range(4), key=four_squares.__getitem__)
    largest = 0.5 * math.sqrt(four_squares[index])
    denominator = 4 * largest
    if index == 0:
        q = (largest, (m21-m12)/denominator,
             (m02-m20)/denominator, (m10-m01)/denominator)
    elif index == 1:
        q = ((m21-m12)/denominator, largest,
             (m01+m10)/denominator, (m02+m20)/denominator)
    elif index == 2:
        q = ((m02-m20)/denominator, (m01+m10)/denominator,
             largest, (m12+m21)/denominator)
    else:
        q = ((m10-m01)/denominator, (m02+m20)/denominator,
             (m12+m21)/denominator, largest)
    length = math.hypot(*q)
    sign = -1.0 if q[0] < 0 else 1.0
    return tuple(sign*v/length for v in q)


def cylinder_transform(start, end, radius):
    """Map a unit cylinder with end planes z=-0.5/+0.5 to two endpoints.

    Zero/near-zero length (<1e-9 m) is rejected as in the original renderer.
    Every non-collapsed direction is retained, including tiny nonzero tilts
    near either vertical pole. There is no epsilon on direction components.
    """
    a, b = _vector3(start, 'start'), _vector3(end, 'end')
    if (isinstance(radius, bool) or not isinstance(radius, (int, float))
            or not math.isfinite(radius) or radius <= 0):
        raise ValueError('Cylinder radius must be a positive finite number')
    delta = tuple(v-u for u, v in zip(a, b))
    length = math.hypot(*delta)
    if not math.isfinite(length) or length < 1e-9:
        raise ValueError('Collapsed or nonfinite cylinder segment')
    dx, dy, dz = delta
    horizontal = math.hypot(dx, dy)
    z = (dx/length, dy/length, dz/length)
    if horizontal == 0.0:
        # Exactly at a pole, the projected world-up direction has zero length.
        # There is no unique roll to recover from endpoints alone.
        x = (1.0, 0.0, 0.0)
        y = (0.0, z[2], 0.0)
    else:
        hx, hy = dx/horizontal, dy/horizontal
        x = (-hy, hx, 0.0)
        y = (-z[2]*hx, -z[2]*hy, horizontal/length)
    location = tuple(u + 0.5*d for u, d in zip(a, delta))
    if not all(math.isfinite(v) for v in location):
        raise ValueError('Nonfinite cylinder midpoint')
    return location, _basis_quaternion(x, y, z), (float(radius), float(radius), length)
