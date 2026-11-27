"""Evaluate an explicitly oracle-assisted, calibrated 2D-to-3D baseline.

The solver subprocess receives only restricted 2D input and its output path.
3D truth, source hashes and image paths stay in this evaluator. This is an API
and process boundary, not a security sandbox. No RGB detection, learned
identity association, temporal tracking or articulated-body fitting is claimed.
"""

import argparse
import base64
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import sys
from xml.sax.saxutils import escape

from camera_geometry import project_orthographic
from make_releve_sequence import _write_json
from orthographic_lift import ASSISTANCE, CAMERA_FIELDS, validate_input
from scene_contract import require_name
from verify_releve_sequence import verify_observations

ROOT = Path(__file__).resolve().parents[1]
CASES = ("clean", "noise_1px", "single_view", "duplicated_view")
SOURCE_PROJECTION_ERROR_BOUND_PX = 0.001
FLOATING_POINT_ALLOWANCE_M = 1e-9
STATIONARITY_TOLERANCE = 1e-8


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _number(value, context):
    _require(isinstance(value, (int, float)) and not isinstance(value, bool),
             context + ": expected a finite number")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    _require(finite, context + ": expected a finite number")
    return value


def _point(value, dimensions, context):
    _require(isinstance(value, (list, tuple)) and len(value) == dimensions,
             f"{context}: expected {dimensions} components")
    return tuple(_number(v, context) for v in value)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def assert_restricted_input(data):
    """Apply experiment requirements after the solver's one schema validator."""
    geometry = validate_input(data)
    _require(data["case"] in CASES, "Unexpected baseline case")
    expected_views = {"front"} if data["case"] == "single_view" else (
        {"front", "front_copy"} if data["case"] == "duplicated_view" else {"front", "diagonal"})
    _require(set(data["cameras"]) == expected_views, "Unexpected input camera set")
    for frame in data["frames"]:
        timestamp = frame["time_seconds"]
        _require(timestamp == (frame["frame"] - 1) / data["fps"], "Source clock changed")
        _require(set(frame["views"]) == expected_views, "Input frame/view coverage differs")
        correspondence = None
        for view in frame["views"].values():
            _require(view["time_seconds"] == timestamp, "Unsynchronized experiment view timestamps")
            people = view["people"]
            _require(people and all(joints for joints in people.values()), "Experiment needs complete correspondences")
            current = {pid: set(joints) for pid, joints in people.items()}
            if correspondence is None:
                correspondence = current
            _require(current == correspondence, "Paired view correspondences differ")
    return geometry


def export_cases(data):
    """Copy only calibration, original times and 2D labeled correspondences."""
    _require(data.get("schema") == "dancemotion.observation.v2", "Expected verified observation-v2 data")
    clean = {"schema": "dancemotion.oracle_2d.v1", "case": "clean", "fps": data["fps"],
             "assistance": list(ASSISTANCE),
             "cameras": {name: {field: copy.deepcopy(data["cameras"][name][field])
                                 for field in sorted(CAMERA_FIELDS)} for name in ("front", "diagonal")},
             "frames": []}
    for frame in data["frames"]:
        views = {}
        for name in ("front", "diagonal"):
            projections = frame["views"][name]["joints_projected_pixels"]
            views[name] = {"time_seconds": frame["time_seconds"], "people": {
                pid: {joint: list(_point(uv, 2, "Projected joint")) for joint, uv in sorted(joints.items())}
                for pid, joints in sorted(projections.items())}}
        clean["frames"].append({"frame": frame["frame"], "time_seconds": frame["time_seconds"], "views": views})
    noise = copy.deepcopy(clean)
    noise["case"] = "noise_1px"
    rng = random.Random(28)
    for frame in noise["frames"]:
        for name in ("front", "diagonal"):
            for joints in frame["views"][name]["people"].values():
                for uv in joints.values():
                    uv[0] += rng.gauss(0.0, 1.0)
                    uv[1] += rng.gauss(0.0, 1.0)
    single = copy.deepcopy(clean)
    single["case"] = "single_view"
    single["cameras"] = {"front": single["cameras"]["front"]}
    duplicate = copy.deepcopy(clean)
    duplicate["case"] = "duplicated_view"
    duplicate["cameras"] = {"front": duplicate["cameras"]["front"],
                            "front_copy": copy.deepcopy(duplicate["cameras"]["front"])}
    for frame in single["frames"]:
        frame["views"] = {"front": frame["views"]["front"]}
    for frame in duplicate["frames"]:
        frame["views"] = {"front": frame["views"]["front"],
                          "front_copy": copy.deepcopy(frame["views"]["front"])}
    cases = dict(zip(CASES, (clean, noise, single, duplicate)))
    for value in cases.values():
        assert_restricted_input(value)
    return cases


def _statistics(errors):
    if not errors:
        return None
    values = sorted(errors)
    location = 0.95 * (len(values) - 1)
    lower = math.floor(location)
    upper = math.ceil(location)
    p95 = values[lower] + (location - lower) * (values[upper] - values[lower])
    return {"mean": math.fsum(values) / len(values),
            "rmse": math.sqrt(math.fsum(v * v for v in values) / len(values)),
            "p95": p95, "max": values[-1]}


def _rows(camera):
    scale = camera["resolution"][0] / camera["ortho_scale"]
    matrix = camera["matrix_world"]
    return ([scale * matrix[j][0] for j in range(3)],
            [-scale * matrix[j][1] for j in range(3)])


def evaluate_case(input_data, output, truth):
    """Evaluate one solver result against supervisor-only 3D truth."""
    expected_geometry = assert_restricted_input(input_data)
    case = input_data["case"]
    _require(isinstance(output, dict) and output.get("schema") == "dancemotion.lifted_joints.v1",
             "Wrong solver output schema")
    _require(output.get("case") == case and type(output.get("fps")) is int
             and output["fps"] == input_data["fps"] == truth["fps"], "Output case/FPS differs")
    frames = output.get("frames")
    _require(isinstance(frames, list) and all(isinstance(f, dict) and type(f.get("frame")) is int for f in frames),
             "Invalid output frames")
    numbers = [f["frame"] for f in input_data["frames"]]
    _require([f.get("frame") for f in frames] == numbers
             and [f["frame"] for f in truth["frames"]] == numbers, "Frame coverage or ordering differs")
    geometry = output.get("geometry")
    _require(geometry == expected_geometry, "Solver geometry diagnostics differ from supplied calibration")
    names = list(input_data["cameras"])
    rank = geometry.get("rank")
    expect_estimates = case in ("clean", "noise_1px")
    _require(type(rank) is int and rank == (3 if expect_estimates else 2), "Unexpected camera geometry rank")
    sigma = _number(geometry.get("smallest_singular_value_px_per_m"), "Smallest singular value")
    _require(sigma >= 0, "Negative singular value")
    if expect_estimates:
        _require(sigma > 0 and _number(geometry.get("condition_number"), "Condition number") >= 1 - 1e-12,
                 "Invalid full-rank conditioning")
    else:
        _require(geometry.get("condition_number") is None, "Unobservable geometry must not claim finite condition")
    clean_bound = (math.sqrt(2.0) * SOURCE_PROJECTION_ERROR_BOUND_PX / sigma + FLOATING_POINT_ALLOWANCE_M
                   if case == "clean" else None)
    all_rows = {name: _rows(camera) for name, camera in input_data["cameras"].items()}
    frobenius = math.sqrt(math.fsum(x * x for rows in all_rows.values() for row in rows for x in row))
    estimated = unobservable = expected_count = 0
    errors = []
    projection_square_sum = 0.0
    projection_count = 0
    largest_stationarity = 0.0
    person_ids = set()
    for given, recovered, reference in zip(input_data["frames"], frames, truth["frames"]):
        context = f"{case} frame {given['frame']}"
        timestamp = given["time_seconds"]
        _require(_number(recovered.get("time_seconds"), context + " time") == timestamp
                 and _number(reference["time_seconds"], context + " reference time") == timestamp,
                 context + ": timestamp differs")
        reference_list = reference["people"]
        _require(isinstance(reference_list, list) and all(isinstance(p, dict) for p in reference_list), "Invalid evaluator truth")
        reference_people = {person["id"]: person for person in reference_list}
        _require(len(reference_people) == len(reference_list), "Duplicate evaluator person ID")
        declared = given["views"][names[0]]["people"]
        people = recovered.get("people")
        _require(isinstance(people, dict) and set(people) == set(reference_people) == set(declared),
                 context + ": person identities differ")
        for pid, reference_person in reference_people.items():
            person_ids.add(pid)
            world = reference_person["joints_world"]
            _require(isinstance(people[pid], dict) and set(people[pid]) == set(world) == set(declared[pid]),
                     context + ": joint identities differ")
            for joint, target in world.items():
                expected_count += 1
                target = _point(target, 3, context + " reference joint")
                record = people[pid][joint]
                _require(isinstance(record, dict), context + ": invalid joint estimate")
                used = record.get("views_used")
                _require(isinstance(used, list) and len(used) == len(set(used)) and set(used) == set(names),
                         context + ": views_used differs from declared evidence")
                if not expect_estimates:
                    _require(record.get("status") == "unobservable"
                             and "position_world" not in record and "reprojection_rms_px" not in record
                             and isinstance(record.get("reason"), str) and bool(record["reason"]),
                             context + ": degenerate geometry must remain unobservable without an invented point")
                    unobservable += 1
                    continue
                _require(record.get("status") == "estimated", context + ": full-rank point was not estimated")
                point = _point(record.get("position_world"), 3, context + " lifted position")
                errors.append(math.dist(point, target))
                squares = []
                gradient = [0.0, 0.0, 0.0]
                for name in names:
                    observed = given["views"][name]["people"][pid][joint]
                    projected = project_orthographic(point, input_data["cameras"][name])
                    residual = [projected[d] - observed[d] for d in range(2)]
                    squares.extend(value * value for value in residual)
                    for d in range(3):
                        gradient[d] += sum(all_rows[name][axis][d] * residual[axis] for axis in range(2))
                square_sum = math.fsum(squares)
                rms = math.sqrt(square_sum / len(names))
                reported = _number(record.get("reprojection_rms_px"), context + " reprojection RMS")
                _require(reported >= 0 and abs(reported - rms) <= 1e-8 * max(1.0, rms),
                         context + ": reported reprojection RMS differs from independent projection")
                stationarity = math.hypot(*gradient) / (frobenius * math.sqrt(square_sum) + 1.0)
                _require(stationarity <= STATIONARITY_TOLERANCE,
                         context + ": estimate fails independent least-squares stationarity")
                largest_stationarity = max(largest_stationarity, stationarity)
                projection_square_sum += square_sum
                projection_count += len(names)
                estimated += 1
    metrics = _statistics(errors)
    if case == "clean":
        _require(metrics["max"] <= clean_bound,
                 f"Clean reconstruction exceeds calibration-derived bound: {metrics['max']} > {clean_bound} m")
    _require(estimated + unobservable == expected_count and expected_count > 0, "Incomplete estimate coverage")
    return {
        "case": case, "assistance": list(ASSISTANCE), "fps": input_data["fps"],
        "frame_count": len(numbers), "frame_numbers": numbers,
        "time_seconds": [f["time_seconds"] for f in input_data["frames"]], "person_ids": sorted(person_ids),
        "joint_count": expected_count, "estimated_count": estimated, "unobservable_count": unobservable,
        "geometry": copy.deepcopy(geometry), "error_3d_m": metrics,
        "reprojection_rms_px": math.sqrt(projection_square_sum / projection_count) if projection_count else None,
        "reprojection_convention": "sqrt(sum(dx^2+dy^2)/number_of_point_view_observations)",
        "maximum_normalized_stationarity": largest_stationarity if estimated else None,
        "stationarity_tolerance": STATIONARITY_TOLERANCE,
        "stationarity_definition": "norm(A^T r) / (norm(A)_F * norm(r) + 1), with pixel equations and r=projected-input",
        "clean_error_bound_m": clean_bound,
        "clean_bound_formula": "sqrt(2) * 0.001 px / smallest_singular_value_px_per_m + 1e-9 m" if case == "clean" else None,
        "p95_convention": "Linear interpolation at 0.95*(N-1) in sorted Euclidean point errors",
    }


def _relative_file(root, value, context):
    _require(isinstance(value, str) and value, context + ": missing path")
    relative = Path(value)
    _require(not relative.is_absolute() and ".." not in relative.parts, context + ": path must be project-relative")
    result = (root / relative).resolve()
    _require(result.is_relative_to(root), context + ": path escapes project")
    return result


def write_overlay(destination, data, outputs, root):
    """Two exact SVG annotation panels over the actual supplied front PNG."""
    reference = next((f for f in data["frames"] if f["frame"] == 37), data["frames"][len(data["frames"]) // 2])
    number = reference["frame"]
    camera = data["cameras"]["front"]
    width, height = camera["resolution"]
    view = reference["views"]["front"]
    image_path = _relative_file(root, view["image"], "Overlay image")
    raw = image_path.read_bytes()
    _require(_sha(raw) == view["sha256"], "Overlay image changed since its render record")
    uri = "data:image/png;base64," + base64.b64encode(raw).decode("ascii")
    gap, header, footer = 24, 100, 42
    panel_width = width + gap
    total_width, total_height = 2 * width + 3 * gap, height + header + footer
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_width}" height="{total_height}" '
             f'viewBox="0 0 {total_width} {total_height}">',
             '<rect width="100%" height="100%" fill="#f4f6f8"/>',
             '<g font-family="sans-serif" fill="#172333">',
             f'<text x="{gap}" y="28" font-size="21">Oracle-assisted joint lifting · front camera · frame {number} '
             f'· t={reference["time_seconds"]:.6f} s</text>',
             f'<text x="{gap}" y="53" font-size="16">Cyan center: source 2D landmark. '
             'Magenta ring: projected reconstructed 3D point. Oracle landmarks include occluded centers.</text>']
    for index, case in enumerate(("clean", "noise_1px")):
        x = gap + index * panel_width
        label = "Clean 2D input" if case == "clean" else "Independent 1 px Gaussian coordinate noise · seed 28"
        parts.append(f'<text x="{x}" y="83" font-size="18">{escape(label)}</text>')
        parts.append(f'<g transform="translate({x} {header})">')
        parts.append(f'<image width="{width}" height="{height}" href="{uri}"/>')
        lifted = next(f for f in outputs[case]["frames"] if f["frame"] == number)["people"]
        for pid, joints in view["joints_projected_pixels"].items():
            for joint, uv in joints.items():
                position = lifted[pid][joint]["position_world"]
                projected = project_orthographic(position, camera)
                title = escape(f"{pid}/{joint}: source=({uv[0]:.4f}, {uv[1]:.4f}); reconstructed=({projected[0]:.4f}, {projected[1]:.4f})")
                parts.append(f'<g><title>{title}</title>'
                             f'<circle cx="{uv[0]:.6f}" cy="{uv[1]:.6f}" r="2.1" fill="#00e6ff"/>'
                             f'<circle cx="{projected[0]:.6f}" cy="{projected[1]:.6f}" r="4.6" '
                             'fill="none" stroke="#ff26b4" stroke-width="1.35"/></g>')
        parts.append('</g>')
    parts.append(f'<text x="{gap}" y="{total_height - 15}" font-size="16">'
                 'Markers show supplied correspondences and independently lifted joint points; '
                 'pixel-scale differences are easiest to inspect after zooming.</text></g></svg>')
    destination.write_text("\n".join(parts) + "\n")
    return {"frame": number, "time_seconds": reference["time_seconds"], "camera": "front",
            "path": str(destination.relative_to(root)), "sha256": _sha(destination.read_bytes()),
            "source_image": view["image"], "source_image_sha256": view["sha256"]}


def run_baseline(observations_path, output_name="lifting_step28", root=ROOT):
    root = Path(root).resolve()
    observations_path = Path(observations_path).expanduser().resolve()
    _require(observations_path.is_relative_to(root), "Observations must be inside this project")
    observation_bytes = observations_path.read_bytes()
    data = json.loads(observation_bytes)
    source_path = _relative_file(root, data.get("source_manifest"), "Source manifest")
    source_bytes = source_path.read_bytes()
    clip = json.loads(source_bytes)
    stage27 = verify_observations(clip, data, root)
    _require(stage27["complete_sequence"], "Step 28 needs the complete verified Step 27 sequence")
    require_name(output_name, "Output name")
    destination = root / "data" / output_name
    _require(not (root / "data").is_symlink() and not destination.is_symlink(), "Refusing symlink output directory")
    _require(not destination.exists(), "Output directory already exists; preserve it and choose a fresh --output-name")
    solver = root / "src" / "orthographic_lift.py"
    solver_bytes = solver.read_bytes()
    inputs = export_cases(data)
    destination.mkdir()
    cases, outputs = {}, {}
    for case, input_data in inputs.items():
        input_path = destination / f"{case}_input.json"
        output_path = destination / f"{case}_output.json"
        _write_json(input_path, input_data)
        input_bytes = input_path.read_bytes()
        result = subprocess.run([sys.executable, str(solver), str(input_path), str(output_path)],
                                capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(f"Solver subprocess failed for {case}:\n{result.stdout}\n{result.stderr}")
        _require(input_path.read_bytes() == input_bytes, "Solver changed its restricted input")
        output_bytes = output_path.read_bytes()
        output = json.loads(output_bytes)
        measured = evaluate_case(input_data, output, data)
        measured.update(input_path=str(input_path.relative_to(root)), input_sha256=_sha(input_bytes),
                        output_path=str(output_path.relative_to(root)), output_sha256=_sha(output_bytes))
        cases[case] = measured
        outputs[case] = output
        if measured["error_3d_m"] is None:
            print(f"LIFTING_CASE_PASS {case}: {measured['unobservable_count']} unobservable; 0 unique estimates", flush=True)
        else:
            print(f"LIFTING_CASE_PASS {case}: {measured['estimated_count']} estimates; "
                  f"3D RMSE={measured['error_3d_m']['rmse']:.9g} m; "
                  f"maximum={measured['error_3d_m']['max']:.9g} m", flush=True)
    overlay = write_overlay(destination / "overlay.svg", data, outputs, root)
    _require(observations_path.read_bytes() == observation_bytes and source_path.read_bytes() == source_bytes
             and solver.read_bytes() == solver_bytes,
             "Source, observations or solver changed during evaluation; final report was not committed")
    for measured in cases.values():
        for role in ("input", "output"):
            path = _relative_file(root, measured[f"{role}_path"], "Case artifact")
            _require(_sha(path.read_bytes()) == measured[f"{role}_sha256"], "Case artifact changed before report commit")
    report = {
        "schema": "dancemotion.lifting_baseline_report.v1", "status": "LIFTING_BASELINE_VERIFIED",
        "assistance": list(ASSISTANCE), "cases": cases, "overlay": overlay,
        "evaluator_provenance": {
            "observations": str(observations_path.relative_to(root)), "observations_sha256": _sha(observation_bytes),
            "source_manifest": str(source_path.relative_to(root)), "source_manifest_sha256": _sha(source_bytes),
            "solver": str(solver.relative_to(root)), "solver_sha256": _sha(solver_bytes)},
        "step27_input_verification": {"complete_sequence": True, "image_count": stage27["image_count"],
                                     "projections_checked": stage27["projections_checked"],
                                     "maximum_projection_error_px": stage27["maximum_projection_error_px"]},
        "noise_experiment": {"case": "noise_1px", "seed": 28, "distribution": "independent Gaussian per coordinate",
                             "mean_px": 0.0, "standard_deviation_px": 1.0,
                             "iteration_order": "source frames; front then diagonal; sorted person IDs and joint names; u then v"},
        "degeneracy_experiments": {"single_view": "front alone",
                                  "duplicated_view": "artificial exact duplicate of front calibration and 2D measurements; not a second physical camera"},
        "clean_bound": {"source_projection_error_bound_per_view_px": SOURCE_PROJECTION_ERROR_BOUND_PX,
                        "floating_point_allowance_m": FLOATING_POINT_ALLOWANCE_M,
                        "formula": "sqrt(2) * per_view_pixel_error / sigma_min + floating_point_allowance_m"},
        "process_boundary": "Separate solver process receives only restricted input/output paths; this is not a security sandbox",
        "limitations": ["Oracle 2D centers include occluded joints and supply exact person/joint correspondences",
                        "No RGB detection, identity inference or temporal tracking is performed",
                        "Each joint is lifted independently; estimates need not satisfy an articulated-body or bone-length model",
                        "Joint centers do not uniquely determine hidden axial rotations, spine detail or shoe state",
                        "Calibrations and source times are supplied; calibration error and synchronization recovery are not tested",
                        "No physical dynamics, support forces, human-data transfer or pretrained pose model is used"],
    }
    report_path = destination / "report.json"
    _write_json(report_path, report)
    print("LIFTING_BASELINE_VERIFIED")
    print("Oracle assistance: labeled 2D centers, including occluded joints; exact person/joint correspondence.")
    print("Clean 3D error bound (m):", cases["clean"]["clean_error_bound_m"])
    print("Camera condition number:", cases["clean"]["geometry"]["condition_number"])
    print("Report:", report_path)
    print("Overlay:", destination / "overlay.svg")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", type=Path, default=ROOT / "data/releve_sequence_observations.json")
    parser.add_argument("--output-name", default="lifting_step28", help="Fresh directory below data/; existing runs are preserved")
    args = parser.parse_args()
    try:
        run_baseline(args.observations, args.output_name)
    except (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError) as error:
        parser.exit(1, f"LIFTING_BASELINE_FAILED: {error}\n")


if __name__ == "__main__":
    main()
