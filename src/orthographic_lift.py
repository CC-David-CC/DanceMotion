"""Oracle-assisted orthographic 2D -> 3D, using only declared sensor inputs.

The input supplies image joint centers (including occluded centers), persistent
person/joint correspondence, synchronized times and fixed camera calibration.
There is no rig, anatomical prior, source motion, 3D truth or pose model here.

Each image contributes two equations in pixel units. A scaled, one-sided Jacobi
SVD solves their least-squares intersection without forming normal equations.
Singular values at or below 1e-8 of the largest are treated as unobservable.
This numerical rank/conditioning rule describes the camera geometry; it is not
a statistical uncertainty interval. A single view, or parallel/opposed viewing
directions, cannot supply depth. Such points have no position_world field.

reprojection_rms_px is the RMS Euclidean 2D error per view, i.e.
sqrt(sum(dx**2 + dy**2) / number_of_views). Off-image coordinates are permitted;
visibility, near/far clipping and physical/anatomical validity are not inferred.
"""

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RANK_RELATIVE_THRESHOLD = 1e-8
CAMERA_RIGID_TOLERANCE = 1e-5
TIMESTAMP_TOLERANCE_SECONDS = 1e-9
ASSISTANCE = ["oracle_joint_centers_including_occluded",
              "oracle_person_and_joint_correspondence"]
CAMERA_FIELDS = {"projection", "resolution", "ortho_scale", "matrix_world",
                 "sensor_fit", "shift", "pixel_aspect", "resolution_percentage"}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _fields(value, expected, context):
    _require(isinstance(value, dict), context + ": expected an object")
    missing, extra = expected - set(value), set(value) - expected
    _require(not missing and not extra,
             f"{context}: fields differ; missing={sorted(map(str, missing))}, unexpected={sorted(map(str, extra))}")


def _number(value, context):
    _require(isinstance(value, (int, float)) and not isinstance(value, bool),
             context + ": expected a finite number")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    _require(finite, context + ": expected a finite number in floating-point range")
    return float(value)


def _vector(value, size, context):
    _require(isinstance(value, (list, tuple)) and len(value) == size,
             f"{context}: expected {size} components")
    return tuple(_number(x, context) for x in value)


def _name(value, context):
    _require(isinstance(value, str) and bool(value.strip()), context + ": expected a nonempty name")
    return value


def _dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b))


def _finite_math(value, context):
    _require(math.isfinite(value), context + ": arithmetic exceeds floating-point range")
    return value


def _camera(name, data):
    context = "camera " + name
    _fields(data, CAMERA_FIELDS, context)
    _require(data["projection"] == "orthographic", context + ": only orthographic projection is supported")
    size = data["resolution"]
    _require(isinstance(size, list) and len(size) == 2
             and all(type(x) is int and x > 0 for x in size), context + ": invalid resolution")
    width, height = (_number(x, context + " resolution") for x in size)
    _require(width >= height, context + ": current camera profile is landscape")
    scale = _number(data["ortho_scale"], context + " ortho_scale")
    _require(scale > 0, context + ": ortho_scale must be positive")
    _require(data["sensor_fit"] == "HORIZONTAL", context + ": expected HORIZONTAL sensor fit")
    _require(_vector(data["shift"], 2, context + " shift") == (0.0, 0.0), context + ": shifted cameras are unsupported")
    _require(_vector(data["pixel_aspect"], 2, context + " pixel aspect") == (1.0, 1.0), context + ": pixels must be square")
    _require(type(data["resolution_percentage"]) is int and data["resolution_percentage"] == 100,
             context + ": resolution percentage must be 100")
    matrix = data["matrix_world"]
    _require(isinstance(matrix, list) and len(matrix) == 4, context + ": expected a 4x4 matrix")
    rows = [_vector(row, 4, context + " matrix") for row in matrix]
    _require(math.dist(rows[3], (0.0, 0.0, 0.0, 1.0)) <= 1e-10, context + ": invalid homogeneous row")
    axes = [tuple(rows[i][j] for i in range(3)) for j in range(3)]
    _require(all(abs(math.hypot(*axis) - 1.0) <= CAMERA_RIGID_TOLERANCE for axis in axes),
             context + ": matrix basis is not rigid")
    _require(all(abs(_dot(axes[i], axes[j])) <= CAMERA_RIGID_TOLERANCE
                 for i, j in ((0, 1), (0, 2), (1, 2))), context + ": matrix basis is not orthogonal")
    a, b, c = axes
    determinant = _dot(a, (b[1] * c[2] - b[2] * c[1],
                          b[2] * c[0] - b[0] * c[2], b[0] * c[1] - b[1] * c[0]))
    _require(abs(determinant - 1.0) <= CAMERA_RIGID_TOLERANCE, context + ": reflected camera basis")
    pixels_per_meter = _finite_math(width / scale, context)
    _require(pixels_per_meter > 0, context + ": pixel scale underflows floating-point range")
    return {"name": name, "center": tuple(rows[i][3] for i in range(3)),
            "rows": [tuple(pixels_per_meter * x for x in axes[0]),
                     tuple(-pixels_per_meter * x for x in axes[1])],
            "principal": (width / 2.0, height / 2.0)}


def _svd_columns(rows):
    """Orthogonalize three columns; returned V columns are right singular vectors."""
    columns = [[row[j] for row in rows] for j in range(3)]
    vectors = [[float(i == j) for i in range(3)] for j in range(3)]
    roundoff_floor = 16 * math.ulp(1.0) * math.hypot(*(x for row in rows for x in row))
    # There are only three columns (and at most four rows). Relative column
    # orthogonality is checked directly, including near-zero singular columns.
    for _ in range(64):
        changed = False
        for p, q in ((0, 1), (0, 2), (1, 2)):
            norm_p, norm_q = math.hypot(*columns[p]), math.hypot(*columns[q])
            # Exact rank deficiency leaves a roundoff-sized column. Continuing
            # to rotate that numerical nullspace cannot improve the equations.
            # This floor is far below the declared 1e-8 observability threshold.
            if min(norm_p, norm_q) <= roundoff_floor:
                continue
            alpha, beta = _dot(columns[p], columns[p]), _dot(columns[q], columns[q])
            gamma = _dot(columns[p], columns[q])
            if gamma == 0.0 or abs(gamma) <= 2e-15 * norm_p * norm_q:
                continue
            tau = (beta - alpha) / (2.0 * gamma)
            t = math.copysign(1.0, tau) / (abs(tau) + math.hypot(1.0, tau))
            cosine = 1.0 / math.hypot(1.0, t)
            sine = cosine * t
            for collection in (columns, vectors):
                old_p, old_q = collection[p], collection[q]
                collection[p] = [cosine * a - sine * b for a, b in zip(old_p, old_q)]
                collection[q] = [sine * a + cosine * b for a, b in zip(old_p, old_q)]
            changed = True
        if not changed:
            break
    else:
        raise ValueError("Camera SVD did not converge")
    order = sorted(range(3), key=lambda j: math.hypot(*columns[j]), reverse=True)
    return [(math.hypot(*columns[j]), columns[j], vectors[j]) for j in order]


class _Geometry:
    """One prepared camera subset, reused for all points and frames using it."""

    def __init__(self, cameras):
        self.cameras = cameras
        self.names = [c["name"] for c in cameras]
        rows = [row for c in cameras for row in c["rows"]]
        self.scale = max(abs(x) for row in rows for x in row)
        _require(self.scale > 0 and math.isfinite(self.scale), "Invalid camera equation scale")
        self.rows = [tuple(x / self.scale for x in row) for row in rows]
        self.svd = _svd_columns(self.rows)
        normalized_singular = [value for value, _, _ in self.svd]
        self.singular = [_finite_math(s * self.scale, "Camera singular value") for s in normalized_singular]
        cutoff = normalized_singular[0] * RANK_RELATIVE_THRESHOLD
        self.rank = sum(s > cutoff for s in normalized_singular)
        _require(self.singular[0] > 0, "Camera singular values underflow floating-point range")
        if self.rank == 3:
            _require(self.singular[-1] > 0, "Smallest singular value underflows floating-point range")
        self.reference = tuple(math.fsum(c["center"][d] / len(cameras) for c in cameras)
                               for d in range(3))
        self.offsets = []
        for c in cameras:
            delta = tuple(_finite_math(c["center"][d] - self.reference[d], "Camera separation") for d in range(3))
            self.offsets.extend(_finite_math(_dot(tuple(x / self.scale for x in row), delta), "Camera offset")
                                for row in c["rows"])

    def report(self):
        return {"camera_ids": self.names, "rank": self.rank,
                "singular_values_px_per_m": self.singular,
                "smallest_singular_value_px_per_m": self.singular[-1],
                "condition_number": self.singular[0] / self.singular[-1] if self.rank == 3 else None,
                "rank_threshold_relative": RANK_RELATIVE_THRESHOLD,
                "rank_threshold_px_per_m": self.singular[0] * RANK_RELATIVE_THRESHOLD,
                "method": "scaled_one_sided_jacobi_svd",
                "meaning": "Numerical observability of pixel equations; not statistical uncertainty"}

    def solve(self, observations):
        if len(self.cameras) < 2 or self.rank < 3:
            return {"status": "unobservable", "views_used": self.names,
                    "reason": ("single_view_cannot_constrain_depth" if len(self.cameras) < 2 else
                               "camera_geometry_rank_below_three_at_declared_threshold")}
        values = []
        for camera in self.cameras:
            for coordinate, principal in zip(observations[camera["name"]], camera["principal"]):
                values.append(_finite_math((coordinate - principal) / self.scale, "Image equation"))
        rhs = [_finite_math(value + offset, "Image equation") for value, offset in zip(values, self.offsets)]
        components = []
        for singular, column, vector in self.svd:
            coefficient = _finite_math(_dot([v / singular for v in column], rhs) / singular,
                                       "Least-squares coefficient")
            components.append((coefficient, vector))
        position = [_finite_math(self.reference[d] + math.fsum(value * vector[d] for value, vector in components),
                                 "Estimated position") for d in range(3)]
        residuals = []
        for camera in self.cameras:
            delta = tuple(_finite_math(position[d] - camera["center"][d], "Reprojection") for d in range(3))
            for observed, principal, row in zip(observations[camera["name"]], camera["principal"], camera["rows"]):
                residuals.append(_finite_math(principal + _dot(row, delta) - observed, "Reprojection"))
        rms = _finite_math(math.hypot(*residuals) / math.sqrt(len(self.cameras)), "Reprojection RMS")
        return {"status": "estimated", "views_used": self.names,
                "position_world": position, "reprojection_rms_px": rms}


def _validate(data):
    _fields(data, {"schema", "case", "fps", "assistance", "cameras", "frames"}, "Input")
    _require(data["schema"] == "dancemotion.oracle_2d.v1", "Unsupported input schema")
    _name(data["case"], "Case")
    fps = data["fps"]
    _require(type(fps) is int and fps > 0, "fps must be a positive integer")
    _number(fps, "fps")
    _require(data["assistance"] == ASSISTANCE, "Expected the exact declared oracle assistance")
    _require(isinstance(data["cameras"], dict) and 1 <= len(data["cameras"]) <= 2,
             "Expected one or two cameras")
    cameras = {}
    for name, camera in data["cameras"].items():
        name = _name(name, "Camera id")
        cameras[name] = _camera(name, camera)
    frames = data["frames"]
    _require(isinstance(frames, list) and frames, "Expected a nonempty frame list")
    previous_number, previous_time = 0, -math.inf
    for frame in frames:
        _fields(frame, {"frame", "time_seconds", "views"}, "Frame")
        number = frame["frame"]
        _require(type(number) is int and number > previous_number,
                 "Frame numbers must be positive, unique and increasing")
        timestamp = _number(frame["time_seconds"], "Frame timestamp")
        try:
            expected_time = (number - 1) / fps
        except OverflowError:
            raise ValueError("Frame timestamp exceeds floating-point range") from None
        _require(math.isfinite(expected_time) and abs(timestamp - expected_time) <= TIMESTAMP_TOLERANCE_SECONDS,
                 "Frame timestamp must equal (frame - 1) / fps")
        _require(timestamp > previous_time, "Frame timestamps must be unambiguous and increasing")
        previous_number, previous_time = number, timestamp
        views = frame["views"]
        _require(isinstance(views, dict) and not (set(views) - set(cameras)), "Frame references unknown cameras")
        for name, view in views.items():
            _fields(view, {"time_seconds", "people"}, "View " + name)
            view_time = _number(view["time_seconds"], "View timestamp")
            _require(abs(view_time - timestamp) <= TIMESTAMP_TOLERANCE_SECONDS,
                     "Per-view timestamp mismatch; synchronized views are required")
            _require(isinstance(view["people"], dict), "View people must be an object")
            for pid, joints in view["people"].items():
                _name(pid, "Person id")
                _require(isinstance(joints, dict), "Person joints must be an object")
                for joint, uv in joints.items():
                    _name(joint, "Joint id")
                    _vector(uv, 2, f"{name}/{pid}/{joint} image coordinate")
    return cameras


def _prepare_input(data):
    cameras = _validate(data)
    names = tuple(sorted(cameras))
    return cameras, _Geometry([cameras[name] for name in names])


def validate_input(data):
    """Validate the complete sensor-only schema and return camera diagnostics.

    The returned dictionary has the same fields as result['geometry']; callers
    can retain it to check a separately executed solver's reported observability.
    It contains no prepared internal arrays, coordinates or hidden truth.
    """
    _, prepared = _prepare_input(data)
    return prepared.report()


def solve_input(data):
    """Lift declared 2D correspondences; never mutate or consult hidden truth."""
    cameras, full_geometry = _prepare_input(data)
    cache = {tuple(full_geometry.names): full_geometry}

    def geometry(names):
        key = tuple(sorted(names))
        if key not in cache:
            cache[key] = _Geometry([cameras[name] for name in key])
        return cache[key]

    frames = []
    for frame in data["frames"]:
        observations = {}
        for name, view in frame["views"].items():
            for pid, joints in view["people"].items():
                for joint, uv in joints.items():
                    observations.setdefault((pid, joint), {})[name] = tuple(float(x) for x in uv)
        people = {}
        for (pid, joint), views in sorted(observations.items()):
            people.setdefault(pid, {})[joint] = geometry(views).solve(views)
        frames.append({"frame": frame["frame"], "time_seconds": frame["time_seconds"], "people": people})
    return {"schema": "dancemotion.lifted_joints.v1", "case": data["case"], "fps": data["fps"],
            "geometry": full_geometry.report(), "frames": frames}


def _json_object(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, f"Duplicate JSON object key: {key}")
        result[key] = value
    return result


def _invalid_json_constant(value):
    raise ValueError(f"Non-finite JSON constant: {value}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        source = args.input.expanduser().resolve(strict=True)
        requested_output = args.output.expanduser()
        _require(source.is_relative_to(ROOT) and source.is_file(), "Input must be a file inside this project")
        _require(not requested_output.exists() and not requested_output.is_symlink(), "Output already exists")
        output = requested_output.resolve()
        _require(output.is_relative_to(ROOT), "Output must remain inside this project")
        data = json.loads(source.read_text(encoding="utf-8"), object_pairs_hook=_json_object,
                          parse_constant=_invalid_json_constant)
        result = solve_input(data)
        encoded = json.dumps(result, indent=2, allow_nan=False) + "\n"
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as handle:
            handle.write(encoded)
    except (OSError, ValueError, OverflowError, ZeroDivisionError) as error:
        parser.exit(1, f"ORTHOGRAPHIC_LIFT_FAILED: {error}\n")
    estimated = sum(j["status"] == "estimated" for f in result["frames"] for p in f["people"].values() for j in p.values())
    unobservable = sum(j["status"] == "unobservable" for f in result["frames"] for p in f["people"].values() for j in p.values())
    print("ORTHOGRAPHIC_LIFT_SUCCESS")
    print("Camera rank:", result["geometry"]["rank"], "Estimated:", estimated, "Unobservable:", unobservable)
    print("Wrote:", output)


if __name__ == "__main__":
    main()
