"""A fixed placement of the existing anchored motion for projected overlap.

No locomotion, new rig, shoe deformation model or camera interface is added.
All source states are constant translations of make_releve_sequence.build_clip.
The source precheck proves separation of conservative whole-surface boxes and
checks the fixed cameras analytically. Actual camera matrices and first-hit
owners must still be measured and checked after Blender renders the sequence.
"""

import copy
import itertools
import json
import math
from pathlib import Path

from camera_geometry import project_orthographic
from kinematics import make_dancer
from make_releve_sequence import (ACTORS, FPS, FRAME_COUNT, TOLERANCE_M,
                                  analyze_clip as analyze_releve,
                                  build_clip as build_releve,
                                  material_anchor_indices, motion_spec)
from scene_contract import validate_scene
from surface_geometry import body_capsules, evaluate_surface

ROOT = Path(__file__).resolve().parents[1]
MODEL = "prescribed_anchored_releve_overlap.v1"
BASE_PLACEMENTS = {"dancer_001": (0.40, 1.10),
                   "dancer_002": (0.40, -1.10),
                   "dancer_003": (-1.55, 1.10)}
TRANSLATIONS = {pid: (BASE_PLACEMENTS[pid][0] - original_x,
                      BASE_PLACEMENTS[pid][1], 0.0)
                for pid, original_x, _ in ACTORS}
MINIMUM_DIAGONAL_GAP_PX = 10.0
MINIMUM_FRAMING_MARGIN = 0.05

# These are evaluator fixture expectations, not measured annotations. The
# renderer must derive every actual owner from the evaluated scene geometry.
WITNESSES = (
    {"camera": "front", "target_id": "dancer_002", "joint": "pelvis", "expected_owner_id": "dancer_001"},
    {"camera": "diagonal", "target_id": "dancer_002", "joint": "pelvis", "expected_owner_id": "dancer_002"},
    {"camera": "front", "target_id": "dancer_001", "joint": "pelvis", "expected_owner_id": "dancer_001"},
    {"camera": "diagonal", "target_id": "dancer_001", "joint": "pelvis", "expected_owner_id": "dancer_001"},
    {"camera": "front", "target_id": "dancer_003", "joint": "pelvis", "expected_owner_id": "dancer_003"},
    {"camera": "diagonal", "target_id": "dancer_003", "joint": "pelvis", "expected_owner_id": "dancer_003"},
)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def scene_specification():
    return {
        "model": MODEL,
        "base_motion": motion_spec(),
        "constant_world_translation_m": {pid: list(value) for pid, value in TRANSLATIONS.items()},
        "purpose": "Fixed projected overlap of separate actors during the existing prescribed anchored motion",
        "state_authority": "Per-frame root_position and local_rotations remain the canonical world state",
        "limitation": "No locomotion, dynamics, learned visibility or anatomical landmark visibility",
    }


def build_clip():
    clip = build_releve()
    for frame in clip["frames"]:
        for person in frame["people"]:
            shift = TRANSLATIONS[person["id"]]
            person["root_position"] = [value + offset for value, offset in zip(person["root_position"], shift)]
    clip["motion"] = scene_specification()
    return clip


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _unit(v):
    length = math.hypot(*v)
    return tuple(x / length for x in v)


def camera_precheck_calibrations():
    """Analytical look-at counterparts of the unchanged fixed camera settings.

    These values are predictions for the source geometry precheck, not Blender
    measurements. A post-render verifier must use the actual returned cameras.
    """
    configurations = {
        "front": ((0, 7, 2.4), (0, 0, 1.0), 5.8, (1100, 750)),
        "diagonal": ((5, 6, 2.5), (0, 0, 1.0), 6.4, (1100, 750)),
        "feet": ((0, 3.8, 0.7), (0, 0, 0.28), 5.6, (1400, 450)),
    }
    cameras = {}
    for name, (origin, target, scale, size) in configurations.items():
        forward = _unit(tuple(target[d] - origin[d] for d in range(3)))
        right = _unit(_cross(forward, (0.0, 0.0, 1.0)))
        up = _cross(right, forward)
        matrix = [[right[d], up[d], -forward[d], origin[d]] for d in range(3)]
        matrix.append([0.0, 0.0, 0.0, 1.0])
        cameras[name] = {"projection": "orthographic", "resolution": list(size), "ortho_scale": scale,
                         "matrix_world": matrix, "sensor_fit": "HORIZONTAL", "shift": [0.0, 0.0],
                         "pixel_aspect": [1.0, 1.0], "resolution_percentage": 100}
    return cameras


def surface_bounds(positions, surface, capsules):
    """Closed axis-aligned box containing the full active reference surface."""
    points = [point for shoe in surface["shoes"].values() for point in shoe["vertices"]]
    lower = [min(p[d] for p in points) for d in range(3)]
    upper = [max(p[d] for p in points) for d in range(3)]
    for capsule in capsules:
        for joint in (capsule.start, capsule.end):
            for d in range(3):
                lower[d] = min(lower[d], positions[joint][d] - capsule.radius)
                upper[d] = max(upper[d], positions[joint][d] + capsule.radius)
    return [lower, upper]


def separating_axis_gap(first, second):
    """A positive gap proves these enclosing boxes, and surfaces, are disjoint."""
    gaps = [max(second[0][d] - first[1][d], first[0][d] - second[1][d]) for d in range(3)]
    axis = max(range(3), key=gaps.__getitem__)
    return axis, gaps[axis]


def projected_bounds(positions, surface, camera, capsules, shoes_only=False):
    points = [project_orthographic(point, camera)
              for shoe in surface["shoes"].values() for point in shoe["vertices"]]
    if not shoes_only:
        pixels_per_meter = camera["resolution"][0] / camera["ortho_scale"]
        for capsule in capsules:
            radius = capsule.radius * pixels_per_meter
            for joint in (capsule.start, capsule.end):
                u, v = project_orthographic(positions[joint], camera)
                points.extend(((u - radius, v - radius), (u + radius, v + radius)))
    return [min(p[0] for p in points), min(p[1] for p in points),
            max(p[0] for p in points), max(p[1] for p in points)]


def analyze_clip(clip):
    validate_scene(clip)
    _require(clip.get("motion") == scene_specification(), "Unexpected overlap scene specification")
    # Reuse the existing canonical motion validator at its original coordinate
    # boundary; do not introduce a second implementation of the motion model.
    original = copy.deepcopy(clip)
    original["motion"] = motion_spec()
    for frame in original["frames"]:
        for person in frame["people"]:
            _require(person["id"] in TRANSLATIONS, "Unexpected actor identity")
            shift = TRANSLATIONS[person["id"]]
            person["root_position"] = [value - offset for value, offset in zip(person["root_position"], shift)]
    canonical_report = analyze_releve(original)

    rig = make_dancer()
    capsules = body_capsules(rig)
    cameras = camera_precheck_calibrations()
    pair_names = list(itertools.combinations(BASE_PLACEMENTS, 2))
    pair_reports = {f"{a}/{b}": {"minimum_separating_axis_gap_m": math.inf,
                                "separating_axes": set(), "minimum_diagonal_horizontal_gap_px": math.inf}
                    for a, b in pair_names}
    margins = {name: math.inf for name in cameras}
    anchors = {}
    maximum_anchor_drift = 0.0
    minimum_clearance = math.inf
    minimum_overlap = [math.inf, math.inf]
    spine_heights = []
    maximum_spine_ray_x_error = 0.0
    witness_reports = [{"camera": w["camera"], "target_id": w["target_id"], "joint": w["joint"],
                        "sample_count": 0, "minimum_target_forward_depth_m": math.inf,
                        "foreground_segment_axis_checks": 0,
                        "other_actor_exclusion_methods": set()} for w in WITNESSES]
    for frame in clip["frames"]:
        boxes, states = {}, {}
        image_bounds = {name: {} for name in cameras}
        for person in frame["people"]:
            pid = person["id"]
            positions, orientations = rig.forward(person["local_rotations"], person["root_position"])
            surface = evaluate_surface(positions, orientations, capsules)
            states[pid] = positions
            minimum_clearance = min(minimum_clearance, surface["minimum_clearance"])
            _require(surface["minimum_clearance"] >= -TOLERANCE_M, "Translated actor penetrates the floor")
            for side in ("left", "right"):
                for anchor_name, index in material_anchor_indices().items():
                    key = pid, side, anchor_name
                    point = surface["shoes"][side]["vertices"][index]
                    if key not in anchors:
                        anchors[key] = point
                    maximum_anchor_drift = max(maximum_anchor_drift, math.dist(point, anchors[key]))
            boxes[pid] = surface_bounds(positions, surface, capsules)
            for name, camera in cameras.items():
                bounds = projected_bounds(positions, surface, camera, capsules, shoes_only=name == "feet")
                image_bounds[name][pid] = bounds
                w, h = camera["resolution"]
                margin = min(bounds[0] / w, bounds[1] / h, 1 - bounds[2] / w, 1 - bounds[3] / h)
                _require(margin >= MINIMUM_FRAMING_MARGIN, f"Analytical {name} camera clips {pid}")
                margins[name] = min(margins[name], margin)
        for a, b in pair_names:
            axis, gap = separating_axis_gap(boxes[a], boxes[b])
            _require(gap > TOLERANCE_M, f"Whole-surface boxes are not separated: {a}/{b}")
            report = pair_reports[f"{a}/{b}"]
            report["minimum_separating_axis_gap_m"] = min(report["minimum_separating_axis_gap_m"], gap)
            report["separating_axes"].add("xyz"[axis])
            first, second = image_bounds["diagonal"][a], image_bounds["diagonal"][b]
            diagonal_gap = max(second[0] - first[2], first[0] - second[2])
            _require(diagonal_gap >= MINIMUM_DIAGONAL_GAP_PX, f"Analytical diagonal view does not separate {a}/{b}")
            report["minimum_diagonal_horizontal_gap_px"] = min(report["minimum_diagonal_horizontal_gap_px"], diagonal_gap)
        near, far = image_bounds["front"]["dancer_001"], image_bounds["front"]["dancer_002"]
        overlap = [min(near[2], far[2]) - max(near[0], far[0]),
                   min(near[3], far[3]) - max(near[1], far[1])]
        _require(all(value > 0 for value in overlap), "Projected overlap pair does not overlap")
        minimum_overlap = [min(old, new) for old, new in zip(minimum_overlap, overlap)]
        # Independent robust witness: the far pelvis projection ray passes
        # through the near actor's thoracic/chest centerline, not a silhouette.
        near, far = states["dancer_001"], states["dancer_002"]
        direction = tuple(-cameras["front"]["matrix_world"][d][2] for d in range(3))
        along_ray = (near["thoracic"][1] - far["pelvis"][1]) / direction[1]
        intersection = tuple(far["pelvis"][d] + along_ray * direction[d] for d in range(3))
        x_error = abs(intersection[0] - near["thoracic"][0])
        maximum_spine_ray_x_error = max(maximum_spine_ray_x_error, x_error)
        _require(along_ray < 0 and x_error < TOLERANCE_M, "Foreground spine is not upstream of the pelvis ray")
        _require(near["thoracic"][2] <= intersection[2] <= near["chest"][2], "Witness ray misses the foreground spine segment")
        spine_heights.append(intersection[2] - near["pelvis"][2])
        # Six specified control rays only. These use enclosing boxes and the
        # proven segment-axis witness, not a second general ray-casting engine.
        for witness, check in zip(WITNESSES, witness_reports):
            camera = cameras[witness["camera"]]
            target_id = witness["target_id"]
            point = states[target_id][witness["joint"]]
            direction = tuple(-camera["matrix_world"][d][2] for d in range(3))
            origin = tuple(camera["matrix_world"][d][3] for d in range(3))
            depth = sum((point[d] - origin[d]) * direction[d] for d in range(3))
            _require(depth > 0 and point[2] > 0 and direction[2] < 0,
                     "Control must be ahead of the camera with floor behind its center")
            u, v = project_orthographic(point, camera)
            for other_id in BASE_PLACEMENTS:
                if other_id == target_id:
                    continue
                if other_id == witness["expected_owner_id"]:
                    _require(witness["camera"] == "front" and target_id == "dancer_002"
                             and other_id == "dancer_001", "No analytical blocker witness for this control")
                    near_lower, near_upper = boxes[other_id]
                    far_lower, far_upper = boxes[target_id]
                    farthest_blocker = sum(((near_upper[d] if direction[d] >= 0 else near_lower[d]) - origin[d])
                                           * direction[d] for d in range(3))
                    nearest_target = sum(((far_lower[d] if direction[d] >= 0 else far_upper[d]) - origin[d])
                                         * direction[d] for d in range(3))
                    _require(farthest_blocker < nearest_target - TOLERANCE_M,
                             "Blocker box is not wholly upstream of target box")
                    check["foreground_segment_axis_checks"] += 1
                    continue
                left, top, right, bottom = image_bounds[witness["camera"]][other_id]
                ray_miss_margin = max(left - u, u - right, top - v, v - bottom)
                if ray_miss_margin > 1.0:
                    check["other_actor_exclusion_methods"].add("ray_outside_projected_enclosing_box")
                    continue
                lower, upper = boxes[other_id]
                nearest_depth = sum(((lower[d] if direction[d] >= 0 else upper[d]) - origin[d])
                                    * direction[d] for d in range(3))
                _require(nearest_depth > depth + TOLERANCE_M,
                         "Control has another actor whose ordering is not proved")
                check["other_actor_exclusion_methods"].add("whole_actor_box_behind_target_center")
            check["sample_count"] += 1
            check["minimum_target_forward_depth_m"] = min(check["minimum_target_forward_depth_m"], depth)
    _require(maximum_anchor_drift <= TOLERANCE_M, "Translated material anchors slide")
    for report in pair_reports.values():
        report["separating_axes"] = sorted(report["separating_axes"])
    for check in witness_reports:
        check["other_actor_exclusion_methods"] = sorted(check["other_actor_exclusion_methods"])
    return {
        "schema": "dancemotion.occlusion_math_report.v1", "motion_model": MODEL,
        "status": "MATH_VALIDATED_RENDER_AND_FIRST_SURFACE_OWNERS_NOT_VALIDATED",
        "frame_count": FRAME_COUNT, "fps": FPS, "person_state_count": FRAME_COUNT * len(BASE_PLACEMENTS),
        "base_placements_xy_m": {pid: list(xy) for pid, xy in BASE_PLACEMENTS.items()},
        "minimum_active_surface_clearance_m": minimum_clearance,
        "maximum_material_anchor_drift_m": maximum_anchor_drift,
        "actor_pair_separation": pair_reports,
        "minimum_front_pair_bound_intersection_pixels": minimum_overlap,
        "analytical_camera_precheck": {
            "provenance": "Analytical look-at matrices from unchanged render_scene fixed-camera settings; not measured Blender calibration",
            "minimum_normalized_framing_margin": margins,
            "required_margin": MINIMUM_FRAMING_MARGIN,
            "required_diagonal_horizontal_gap_pixels": MINIMUM_DIAGONAL_GAP_PX,
        },
        "pelvis_ray_geometry_precheck": {
            "target_id": "dancer_002", "joint": "pelvis", "camera": "front",
            "intersected_segment_actor_id": "dancer_001", "segment": ["thoracic", "chest"],
            "intersection_height_above_foreground_pelvis_m": [min(spine_heights), max(spine_heights)],
            "maximum_axis_x_error_m": maximum_spine_ray_x_error,
            "interpretation": "The analytical target ray crosses the foreground segment axis; actual first surface ownership remains a renderer measurement",
        },
        "six_control_geometry_prechecks": {
            "status": "ANALYTICAL_PRECHECK_ONLY",
            "target_enclosure": "Every control targets its owner's pelvis sphere center, not a surface landmark",
            "controls": witness_reports,
        },
        "canonical_motion_analysis_after_inverse_translation": canonical_report,
        "limitations": ["Fixed actor placement, no locomotion or physical support model",
                        "Disjoint enclosing boxes prove inter-person separation of these reference surfaces, not self-collision freedom",
                        "Projected overlap and first-hit owner are not anatomical landmark visibility",
                        "Blender camera, evaluated-mesh ray, image and playback checks remain outstanding"],
    }


def _fresh_path(name):
    path = ROOT / "data" / name
    for part in (path, *path.parents):
        if part == ROOT:
            break
        _require(not part.is_symlink(), f"Refusing symlink output: {part}")
    _require(path.resolve().is_relative_to(ROOT), "Output escapes project")
    _require(not path.exists(), f"Output already exists; preserving it: {path}")
    return path


def main():
    source = _fresh_path("occlusion_sequence.json")
    report_path = _fresh_path("occlusion_sequence_math_report.json")
    clip = build_clip()
    report = analyze_clip(clip)
    payloads = [(source, json.dumps(clip, indent=2, allow_nan=False) + "\n"),
                (report_path, json.dumps(report, indent=2, allow_nan=False) + "\n")]
    source.parent.mkdir(parents=True, exist_ok=True)
    for path, text in payloads:
        with path.open("x", encoding="utf-8") as handle:
            handle.write(text)
    print("OCCLUSION_SEQUENCE_DATA_SUCCESS")
    print("96 frames at 24 fps; fixed placements; original anchored motion preserved")
    print("Minimum actor-box separating gap (m):", min(p["minimum_separating_axis_gap_m"] for p in report["actor_pair_separation"].values()))
    print("Minimum diagonal horizontal gap (pixels):", min(p["minimum_diagonal_horizontal_gap_px"] for p in report["actor_pair_separation"].values()))
    print("Wrote:", source)
    print("Wrote:", report_path)
    print("Blender first-surface ownership and local playback still require validation.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as error:
        raise SystemExit(f"OCCLUSION_SEQUENCE_FAILED: {error}") from None
