"""Check rendered observations against their exact prescribed motion source.

CPU checks cover source/FK/surfaces, annotations, image integrity and framing.
Blender geometry audits are checked as recorded evidence, not rerun here.
Sparse selections remain smoke samples; this program does not verify playback.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct

from camera_geometry import project_orthographic
from kinematics import make_dancer
from make_releve_sequence import analyze_clip, _write_json
from scene_contract import surface_specification, validate_scene
from shoe_geometry import shoe_region_indices
from surface_geometry import body_capsules, evaluate_surface

ROOT = Path(__file__).resolve().parents[1]
GEOMETRY_TOLERANCE_M = 1e-6
STATE_TOLERANCE = 1e-10
PROJECTION_TOLERANCE_PX = 0.001
FRAME_MARGIN = 0.05


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _number(value, context):
    _require(isinstance(value, (int, float)) and not isinstance(value, bool)
             and math.isfinite(value), f"{context}: expected a finite number")
    return value


def _vector(value, size, context):
    _require(isinstance(value, (list, tuple)) and len(value) == size,
             f"{context}: expected {size} components")
    return tuple(_number(v, context) for v in value)


def _distance(actual, expected, context, tolerance=STATE_TOLERANCE):
    actual = _vector(actual, len(expected), context)
    error = math.dist(actual, expected)
    _require(error <= tolerance, f"{context}: discrepancy {error}")
    return error


def _inside(path_text, directory, context):
    _require(isinstance(path_text, str) and path_text, f"{context}: missing path")
    relative = Path(path_text)
    _require(not relative.is_absolute() and ".." not in relative.parts,
             f"{context}: expected a project-relative path")
    path = (directory / relative).resolve()
    _require(path.is_relative_to(directory), f"{context}: path escapes project")
    return path


def _camera_contract(camera, context):
    _require(isinstance(camera, dict), context + ": camera must be an object")
    _require(camera.get("projection") == "orthographic", context + ": wrong projection")
    size = camera.get("resolution")
    _require(isinstance(size, list) and len(size) == 2
             and all(type(v) is int and v > 0 for v in size), context + ": invalid resolution")
    _require(size[0] >= size[1], context + ": current projection contract is landscape")
    _require(_number(camera.get("ortho_scale"), context) > 0, context + ": invalid scale")
    _require(camera.get("sensor_fit") == "HORIZONTAL", context + ": wrong sensor fit")
    _require(camera.get("shift") == [0.0, 0.0], context + ": camera shift is unsupported")
    _require(camera.get("pixel_aspect") == [1.0, 1.0], context + ": pixels must be square")
    _require(camera.get("resolution_percentage") == 100, context + ": resolution must be 100%")
    matrix = camera.get("matrix_world")
    _require(isinstance(matrix, list) and len(matrix) == 4, context + ": invalid matrix")
    rows = [_vector(row, 4, context + " matrix") for row in matrix]
    _distance(rows[3], (0.0, 0.0, 0.0, 1.0), context + " homogeneous row")
    # The independent helper inverts a rigid transform by transposition.
    for a in range(3):
        for b in range(3):
            dot = sum(rows[i][a] * rows[i][b] for i in range(3))
            _require(abs(dot - (1.0 if a == b else 0.0)) <= 1e-5,
                     context + ": camera matrix is not rigid")
    determinant = (rows[0][0] * (rows[1][1] * rows[2][2] - rows[1][2] * rows[2][1])
                   - rows[0][1] * (rows[1][0] * rows[2][2] - rows[1][2] * rows[2][0])
                   + rows[0][2] * (rows[1][0] * rows[2][1] - rows[1][1] * rows[2][0]))
    _require(abs(determinant - 1.0) <= 1e-5, context + ": reflected camera basis")


def _check_image(view, camera, root, context):
    path = _inside(view.get("image"), root, context + " image")
    _require(path.is_relative_to((root / "renders").resolve()),
             context + ": image must be inside renders/")
    raw = path.read_bytes()
    _require(len(raw) >= 33 and raw[:8] == b"\x89PNG\r\n\x1a\n"
             and raw[8:12] == struct.pack(">I", 13) and raw[12:16] == b"IHDR",
             context + ": invalid PNG header")
    _require(list(struct.unpack(">II", raw[16:24])) == camera["resolution"],
             context + ": PNG dimensions disagree with calibration")
    digest = hashlib.sha256(raw).hexdigest()
    _require(view.get("sha256") == digest, context + ": PNG SHA-256 mismatch")
    return path, len(raw)


def _bounds(points):
    return [min(p[0] for p in points), min(p[1] for p in points),
            max(p[0] for p in points), max(p[1] for p in points)]


def _coverage_bounds(positions, surface, camera, coverage, capsules):
    points = [project_orthographic(vertex, camera)
              for shoe in surface["shoes"].values() for vertex in shoe["vertices"]]
    if coverage == "body":
        pixels_per_meter = camera["resolution"][0] / camera["ortho_scale"]
        for capsule in capsules:
            radius = capsule.radius * pixels_per_meter
            for joint in (capsule.start, capsule.end):
                u, v = project_orthographic(positions[joint], camera)
                points.extend(((u - radius, v - radius), (u + radius, v + radius)))
    return _bounds(points)


def verify_observations(clip, data, root):
    """Return a measured report or raise ValueError/OSError on inconsistency."""
    root = Path(root).resolve()
    validate_scene(clip)
    math_report = analyze_clip(clip)
    _require(isinstance(data, dict), "Observations must be an object")
    _require(data.get("schema") == "dancemotion.observation.v2", "Wrong observation schema")
    _require(type(data.get("fps")) is int and data["fps"] == clip["fps"], "Observation FPS mismatch")
    source = _inside(data.get("source_manifest"), root, "Source manifest")
    source_bytes = source.read_bytes()
    _require(hashlib.sha256(source_bytes).hexdigest() == data.get("source_sha256"),
             "Source manifest SHA-256 mismatch")
    _require(json.loads(source_bytes) == clip, "Supplied clip differs from source manifest")

    rig = make_dancer()
    capsules = body_capsules(rig)
    region_indices = shoe_region_indices()
    expected_rig = {name: {"parent": joint.parent, "offset": list(joint.offset)}
                    for name, joint in rig.joints.items()}
    _require(data.get("rig") == expected_rig, "Observation rig differs from canonical rig")
    _require(data.get("surface_geometry") == surface_specification(rig),
             "Observation surface specification differs from active surfaces")
    source_frames = {frame["frame"]: frame for frame in clip["frames"]}
    source_numbers = list(source_frames)
    selection = data.get("render_selection")
    _require(isinstance(selection, dict), "Missing render selection")
    _require(selection.get("source_frame_numbers") == source_numbers, "Source frame coverage mismatch")
    rendered = selection.get("rendered_frame_numbers")
    _require(isinstance(rendered, list) and rendered and all(type(n) is int for n in rendered),
             "Invalid rendered frame numbers")
    _require(len(set(rendered)) == len(rendered)
             and rendered == [n for n in source_numbers if n in set(rendered)],
             "Rendered frames must be a unique, ordered source subset")
    frames = data.get("frames")
    _require(isinstance(frames, list) and all(isinstance(f, dict) for f in frames)
             and [f.get("frame") for f in frames] == rendered,
             "Observation frames do not match declared render coverage")

    ids = sorted(person["id"] for person in clip["frames"][0]["people"])
    expected_scope = {
        "front": {"purpose": "scene", "target_ids": ids, "coverage": "body"},
        "diagonal": {"purpose": "scene", "target_ids": ids, "coverage": "body"},
        "feet": {"purpose": "diagnostic", "target_ids": ids, "coverage": "shoes"},
        **{f"shoe_{pid}": {"purpose": "diagnostic", "target_ids": [pid], "coverage": "shoes"}
           for pid in ids},
    }
    cameras = data.get("cameras")
    _require(isinstance(cameras, dict) and set(cameras) == set(expected_scope), "Camera coverage mismatch")
    _require(data.get("camera_scope") == expected_scope, "Camera scope does not describe expected targets")
    for name, camera in cameras.items():
        _camera_contract(camera, name)

    projection_count = joint_state_count = person_count = image_bytes = 0
    maximum_projection_error = maximum_joint_error = maximum_orientation_error = 0.0
    maximum_surface_error = maximum_region_error = 0.0
    minimum_clearance = math.inf
    image_paths = set()
    coverage_report = {name: {"scope": scope, "bounds_pixels": None,
                              "minimum_normalized_margin": math.inf, "target_checks": 0}
                       for name, scope in expected_scope.items()}
    audit_totals = {"shoe_vertices_checked": 0, "body_primitives_checked": 0,
                    "max_shoe_vertex_error_m": 0.0, "max_body_transform_error_m": 0.0,
                    "max_shoe_clearance_error_m": 0.0}
    primitives_per_actor = sum(1 if v.start == v.end else 3 for v in capsules)

    for frame in frames:
        number = frame["frame"]
        context = f"frame {number}"
        _require(type(frame.get("sample_index")) is int and frame["sample_index"] == number - 1,
                 context + ": incorrect sample index")
        _require(abs(_number(frame.get("time_seconds"), context) - (number - 1) / clip["fps"]) <= 1e-12,
                 context + ": incorrect source timestamp")
        source_people = {p["id"]: p for p in source_frames[number]["people"]}
        people_list = frame.get("people")
        _require(isinstance(people_list, list) and len(people_list) == len(source_people)
                 and all(isinstance(p, dict) and isinstance(p.get("id"), str) for p in people_list),
                 context + ": wrong person count")
        people = {p["id"]: p for p in people_list}
        _require(set(people) == set(source_people), context + ": changed or duplicated identity")
        expected_states = {}
        expected_shoe_vertices = 0
        for pid, person in people.items():
            person_context = f"{context} {pid}"
            original = source_people[pid]
            for field in ("root_position", "local_rotations"):
                _require(person.get(field) == original[field], person_context + ": source state differs in " + field)
            _require(person.get("intent_label") == original.get("intent_label"), person_context + ": intent differs")
            positions, orientations = rig.forward(original["local_rotations"], original["root_position"])
            surface = evaluate_surface(positions, orientations, capsules)
            expected_states[pid] = (positions, surface)
            _require(set(person.get("joints_world", {})) == set(positions), person_context + ": missing joints")
            _require(set(person.get("orientations_world", {})) == set(orientations), person_context + ": missing orientations")
            for joint in positions:
                maximum_joint_error = max(maximum_joint_error, _distance(
                    person["joints_world"][joint], positions[joint], person_context + " joint " + joint))
                maximum_orientation_error = max(maximum_orientation_error, _distance(
                    person["orientations_world"][joint], orientations[joint], person_context + " orientation " + joint))
                joint_state_count += 1
            actual_clearances = person.get("surface_floor_clearances")
            _require(isinstance(actual_clearances, dict) and set(actual_clearances) == set(surface["clearances"]),
                     person_context + ": incomplete surface clearances")
            for name, expected in surface["clearances"].items():
                actual = _number(actual_clearances[name], person_context + " clearance")
                error = abs(actual - expected)
                _require(error <= STATE_TOLERANCE, person_context + ": surface clearance differs")
                maximum_surface_error = max(maximum_surface_error, error)
                minimum_clearance = min(minimum_clearance, actual)
                _require(actual >= -STATE_TOLERANCE, person_context + ": floor penetration")
            regions = person.get("shoe_region_samples")
            _require(isinstance(regions, dict) and set(regions) == set(surface["shoe_region_samples"]),
                     person_context + ": incomplete shoe regions")
            for name, expected in surface["shoe_region_samples"].items():
                actual = regions[name]
                _require(isinstance(actual, dict), person_context + ": invalid shoe region")
                side, region = name.split("_", 1)
                index = actual.get("vertex_index")
                _require(type(index) is int and index in region_indices[region],
                         person_context + ": vertex is outside its named shoe region")
                vertex = surface["shoes"][side]["vertices"][index]
                # Several material vertices can share the region minimum.
                # Their indices need not agree with the independent argmin,
                # but the emitted point must be that vertex and a minimum.
                _require(abs(vertex[2] - expected["clearance"]) <= STATE_TOLERANCE,
                         person_context + ": region vertex is not a minimum")
                maximum_region_error = max(maximum_region_error, _distance(
                    actual.get("position"), vertex, person_context + " region " + name))
                _require(abs(_number(actual.get("clearance"), person_context) - vertex[2]) <= STATE_TOLERANCE,
                         person_context + ": region clearance differs")
            expected_shoe_vertices += sum(len(shoe["vertices"]) for shoe in surface["shoes"].values())
            person_count += 1

        audit = frame.get("geometry_audit")
        _require(isinstance(audit, dict), context + ": missing Blender geometry audit")
        for key, expected in (("shoe_vertices_checked", expected_shoe_vertices),
                              ("body_primitives_checked", len(people) * primitives_per_actor)):
            _require(type(audit.get(key)) is int and audit[key] == expected, context + ": incomplete Blender " + key)
            audit_totals[key] += audit[key]
        for key in ("max_shoe_vertex_error_m", "max_body_transform_error_m", "max_shoe_clearance_error_m"):
            value = _number(audit.get(key), context + " " + key)
            _require(0.0 <= value <= GEOMETRY_TOLERANCE_M, context + ": Blender geometry error exceeds tolerance")
            audit_totals[key] = max(audit_totals[key], value)

        views = frame.get("views")
        _require(isinstance(views, dict) and set(views) == set(cameras), context + ": incomplete frame/view coverage")
        for name, camera in cameras.items():
            view_context = f"{context} {name}"
            view = views[name]
            _require(isinstance(view, dict), view_context + ": view must be an object")
            image_path, byte_count = _check_image(view, camera, root, view_context)
            _require(image_path not in image_paths, view_context + ": image path reused by another frame/view")
            image_paths.add(image_path)
            image_bytes += byte_count
            projections = view.get("joints_projected_pixels")
            _require(isinstance(projections, dict) and set(projections) == set(people), view_context + ": projected identities differ")
            for pid, (positions, surface) in expected_states.items():
                landmarks = projections[pid]
                _require(isinstance(landmarks, dict) and set(landmarks) == set(positions), view_context + ": incomplete landmarks")
                for joint, xyz in positions.items():
                    error = _distance(landmarks[joint], project_orthographic(xyz, camera),
                                      f"{view_context} {pid}/{joint} projection", PROJECTION_TOLERANCE_PX)
                    _require(error < PROJECTION_TOLERANCE_PX, view_context + ": projection reaches error limit")
                    maximum_projection_error = max(maximum_projection_error, error)
                    projection_count += 1
                scope = expected_scope[name]
                if pid not in scope["target_ids"]:
                    continue
                bounds = _coverage_bounds(positions, surface, camera, scope["coverage"], capsules)
                width, height = camera["resolution"]
                left, top, right, bottom = bounds
                margin = min(left / width, top / height, 1.0 - right / width, 1.0 - bottom / height)
                _require(margin >= FRAME_MARGIN, f"{view_context} {pid}: target clips required 5% framing margin ({margin})")
                coverage = coverage_report[name]
                previous = coverage["bounds_pixels"]
                coverage["bounds_pixels"] = bounds if previous is None else [
                    min(previous[0], left), min(previous[1], top), max(previous[2], right), max(previous[3], bottom)]
                coverage["minimum_normalized_margin"] = min(coverage["minimum_normalized_margin"], margin)
                coverage["target_checks"] += 1

    complete = rendered == source_numbers
    render_seconds = data.get("render_seconds")
    if render_seconds is not None:
        _require(_number(render_seconds, "Render duration") >= 0, "Negative render duration")
    return {
        "schema": "dancemotion.releve_observation_report.v1",
        "status": "RELEVE_SEQUENCE_VERIFIED" if complete else "RELEVE_SMOKE_VERIFIED",
        "complete_sequence": complete,
        "source_manifest": data["source_manifest"], "source_sha256": data["source_sha256"],
        "fps": clip["fps"], "source_frame_count": len(source_numbers), "rendered_frame_count": len(rendered),
        "rendered_frame_numbers": rendered, "rendered_time_seconds": [(n - 1) / clip["fps"] for n in rendered],
        "view_count": len(cameras), "image_count": len(image_paths), "image_bytes": image_bytes,
        "render_seconds_recorded_by_blender": render_seconds,
        "person_states_checked": person_count, "joint_states_checked": joint_state_count,
        "projections_checked": projection_count, "maximum_projection_error_px": maximum_projection_error,
        "maximum_joint_error_m": maximum_joint_error, "maximum_orientation_component_distance": maximum_orientation_error,
        "maximum_surface_clearance_error_m": maximum_surface_error, "maximum_shoe_region_position_error_m": maximum_region_error,
        "minimum_active_surface_clearance_m": minimum_clearance,
        "camera_coverage": coverage_report, "required_normalized_margin": FRAME_MARGIN,
        "geometry_audit_recorded_by_blender": audit_totals,
        "geometry_audit_tolerance_m": GEOMETRY_TOLERANCE_M,
        "projection_tolerance_px": PROJECTION_TOLERANCE_PX,
        "source_motion_analysis": math_report,
        "limitations": ["Geometry audit values are recorded Blender evidence; this verifier does not rerun Blender",
                        "PNG headers, dimensions and recorded file hashes are checked; image content is not a learned perception result",
                        "Projected coordinates and framing do not establish landmark visibility",
                        "Sparse renders verify only the selected source times; full-source mathematics is reported separately",
                        "Local video playback, physical balance, support forces and learned tracking remain outside this check"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", nargs="?", type=Path,
                        default=ROOT / "data" / "releve_smoke_observations.json")
    parser.add_argument("--report", type=Path, help="Default: replace _observations with _report beside the observations")
    args = parser.parse_args()
    try:
        observations = args.observations.resolve()
        _require(observations.is_relative_to(ROOT), "Observation file must be inside this project")
        data = json.loads(observations.read_text())
        source = _inside(data.get("source_manifest"), ROOT, "Source manifest")
        clip = json.loads(source.read_text())
        report = verify_observations(clip, data, ROOT)
        stem = observations.stem.removesuffix("_observations")
        destination = (args.report or observations.with_name(stem + "_report.json")).resolve()
        _require(destination.is_relative_to(ROOT / "data"), "Report must be inside project data/")
        _require(destination not in (observations, source), "Report must not overwrite source or observations")
        _write_json(destination, report)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        parser.exit(1, f"RELEVE_VERIFICATION_FAILED: {error}\n")
    print(report["status"])
    print("Source frames:", report["source_frame_count"], "Rendered frames:", report["rendered_frame_count"])
    print("Images:", report["image_count"], "Independent projections:", report["projections_checked"])
    print("Maximum reprojection error (pixels):", report["maximum_projection_error_px"])
    print("Minimum active-surface clearance (m):", report["minimum_active_surface_clearance_m"])
    print("Maximum material-anchor drift in full source (m):",
          report["source_motion_analysis"]["maximum_material_anchor_drift_m"])
    for name, coverage in report["camera_coverage"].items():
        print(f"Framing {name}: bounds_px="
              f"{tuple(round(x, 3) for x in coverage['bounds_pixels'])} "
              f"minimum_margin={100 * coverage['minimum_normalized_margin']:.2f}% "
              f"target_checks={coverage['target_checks']}")
    print("Blender geometry audit:", report["geometry_audit_recorded_by_blender"])
    if report["render_seconds_recorded_by_blender"] is not None:
        print("Recorded render seconds:", report["render_seconds_recorded_by_blender"])
    print("Report:", destination)
    print("Local playback remains a separate operator check.")


if __name__ == "__main__":
    main()
