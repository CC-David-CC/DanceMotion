"""Camera projection independent of Blender.

Conventions:
    World: X right, Y forward, Z up.
    Blender camera: local X right, Y up, -Z forward.
    Images: origin top-left, U right, V down.
    Orthographic scale: Blender's camera convention.
    Pixel aspect ratio: 1:1 for current synthetic cameras.
"""


def world_to_camera(point, matrix_world):
    """Transform a world point into Blender camera coordinates."""

    relative = [
        point[i] - matrix_world[i][3]
        for i in range(3)
    ]

    # Inverse rigid transformation:
    # R_inverse = transpose(R).
    return tuple(
        sum(
            matrix_world[i][axis] * relative[i]
            for i in range(3)
        )
        for axis in range(3)
    )


def project_orthographic(point, camera):
    """Project a world point to image pixel coordinates."""

    width, height = camera["resolution"]
    scale = camera["ortho_scale"]

    if width <= 0 or height <= 0 or scale <= 0:
        raise ValueError("Invalid camera parameters")

    x, y, z = world_to_camera(
        point,
        camera["matrix_world"],
    )

    if z >= 0:
        raise ValueError("Point is behind the camera")

    # Blender's orthographic scale spans the larger
    # image dimension for square pixels.
    pixels_per_meter = max(width, height) / scale

    return (
        width / 2 + x * pixels_per_meter,
        height / 2 - y * pixels_per_meter,
    )
