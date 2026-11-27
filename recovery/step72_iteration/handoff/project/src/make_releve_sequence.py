"""A small prescribed motion fixture on the existing canonical body/surfaces.

The material MTP/toe underside vertices remain fixed by whole-body translation.
This is a geometric constraint, not a force, balance or dance-validity solver.
No args writes only this fixture's manifest and mathematical report in data/.
"""

import json
import math
import os
from pathlib import Path
import tempfile

from foot_states import generate_foot_state, qx
from kinematics import make_dancer
from shoe_geometry import STATIONS, shoe_region_indices
from surface_geometry import body_capsules, evaluate_surface

ROOT = Path(__file__).resolve().parents[1]
MODEL = "prescribed_anchored_releve.v1"
FPS, FRAME_COUNT = 24, 96
RISE, HOLD, FALL = 24, 8, 24
PEAK_DEGREES = 35.0
RADIAL = 12
SIDES = ("left", "right")
ACTORS = (("dancer_001", -1.55, 8),
          ("dancer_002", 0.0, 16),
          ("dancer_003", 1.55, 24))
TOLERANCE_M = 1e-9


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _vector(value, size, context):
    _require(isinstance(value, (tuple, list)) and len(value) == size,
             f"{context}: expected {size} components")
    _require(all(isinstance(v, (float, int)) and not isinstance(v, bool)
                 and math.isfinite(v) for v in value),
             f"{context}: components must be finite numbers")
    return tuple(value)


def material_anchor_indices():
    """Semantic ring lookup; persistent indices, never a posed argmin."""
    result = {}
    for joint in ("mtp", "toe"):
        rings = [i for i, station in enumerate(STATIONS)
                 if station[0] == joint and station[1] == 0.0]
        _require(len(rings) == 1, f"Expected one neutral {joint} shoe ring")
        result[joint] = rings[0] * RADIAL + 3 * RADIAL // 4
    return result


def smoothstep5(u):
    """Quintic ramp: first and second derivatives vanish at 0 and 1."""
    _require(math.isfinite(u) and 0.0 <= u <= 1.0, "Ramp parameter outside [0,1]")
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def motion_weight(sample_index, start):
    """One flat/rise/peak/fall/flat envelope, evaluated at exact sample indices."""
    if sample_index <= start:
        return 0.0
    if sample_index < start + RISE:
        return smoothstep5((sample_index - start) / RISE)
    if sample_index <= start + RISE + HOLD:
        return 1.0
    if sample_index < start + RISE + HOLD + FALL:
        return 1.0 - smoothstep5((sample_index - start - RISE - HOLD) / FALL)
    return 0.0


def intent(weight):
    if weight == 0.0:
        return "flat"
    if weight == 1.0:
        return "demi_pointe"
    return "transition"


def motion_spec():
    return {
        "model": MODEL,
        "provenance": "Procedural prescribed kinematics; no recorded human motion or pose weights",
        "timing": "sample_index = frame - 1; timestamp_seconds = sample_index / fps",
        "ramp": "quintic 6u^5 - 15u^4 + 10u^3; C2 joins, not continuous jerk",
        "rise_sample_intervals": RISE, "peak_hold_sample_intervals": HOLD,
        "fall_sample_intervals": FALL,
        "peak_ankle_degrees": -PEAK_DEGREES,
        "peak_mtp_degrees": PEAK_DEGREES,
        "actors": [{"id": pid, "world_x": x, "start_sample_index": start}
                   for pid, x, start in ACTORS],
        "anchors": {"shoe_radial": RADIAL, "material_vertex_indices": material_anchor_indices(),
                    "constraint": "Both MTP/toe underside vertices on both shoes retain their neutral world positions; translation is applied to the root"},
        "limitation": "Geometric support prescription only; no balance, force, self-collision or physically validated releve",
    }


def _neutral_targets(rig, x):
    state = generate_foot_state(rig, 0.0, 0.0)
    return {
        side: {name: (point[0] + x, point[1], point[2])
               for name, index in material_anchor_indices().items()
               for point in (state["surface"]["shoes"][side]["vertices"][index],)}
        for side in SIDES
    }


def _check_anchors(surface, targets, context):
    errors = []
    for side in SIDES:
        for name, index in material_anchor_indices().items():
            actual = surface["shoes"][side]["vertices"][index]
            error = math.dist(actual, targets[side][name])
            _require(error <= TOLERANCE_M, f"{context}: {side} {name} material anchor drift {error} m")
            errors.append(error)
    return max(errors)


def build_clip():
    """Derive one canonical state per actor/time; rendering performs no correction."""
    rig = make_dancer()
    capsules = body_capsules(rig)
    targets = {pid: _neutral_targets(rig, x) for pid, x, _ in ACTORS}
    anchor_index = material_anchor_indices()["mtp"]
    frames = []
    for sample_index in range(FRAME_COUNT):
        people = []
        for pid, x, start in ACTORS:
            weight = motion_weight(sample_index, start)
            state = generate_foot_state(rig, -PEAK_DEGREES * weight, PEAK_DEGREES * weight)
            posed = state["surface"]["shoes"]["left"]["vertices"][anchor_index]
            target = targets[pid]["left"]["mtp"]
            # Keep the existing surface-derived Z; solve only whole-body XY.
            root = (target[0] - posed[0], target[1] - posed[1], state["root_position"][2])
            positions, orientations = rig.forward(state["local_rotations"], root)
            surface = evaluate_surface(positions, orientations, capsules)
            _check_anchors(surface, targets[pid], f"frame {sample_index + 1} {pid}")
            _require(surface["minimum_clearance"] >= -TOLERANCE_M, "Surface penetrates floor")
            people.append({"id": pid, "root_position": list(root),
                           "local_rotations": {name: list(q) for name, q in state["local_rotations"].items()},
                           "intent_label": intent(weight)})
        frames.append({"frame": sample_index + 1, "people": people})
    return {"schema": "dancemotion.scene.v1", "fps": FPS,
            "motion": motion_spec(), "frames": frames}


def _finite_difference_peak(points, order):
    values = [tuple(p) for p in points]
    for _ in range(order):
        values = [tuple((b[d] - a[d]) * FPS for d in range(len(a)))
                  for a, b in zip(values, values[1:])]
    return max(math.sqrt(sum(v * v for v in value)) for value in values)


def _minimum_set(vertices, indices):
    height = min(vertices[i][2] for i in indices)
    return tuple(i for i in indices if vertices[i][2] - height <= TOLERANCE_M)


def _set_changes(values):
    return sum(a != b for a, b in zip(values, values[1:]))


def analyze_clip(clip):
    """Validate this exact fixture and measure temporal geometry, without bpy.

    The report is ground-truth-side diagnostics. It is not an observer input.
    Finite differences describe sampled trajectories, not continuous dynamics.
    """
    _require(isinstance(clip, dict), "Scene must be an object")
    _require(clip.get("schema") == "dancemotion.scene.v1", "Wrong scene schema")
    _require(type(clip.get("fps")) is int and clip["fps"] == FPS, "Fixture fps must be 24")
    _require(clip.get("motion") == motion_spec(), "Motion metadata does not describe this fixture")
    frames = clip.get("frames")
    _require(isinstance(frames, list) and len(frames) == FRAME_COUNT, "Expected 96 frames")
    rig = make_dancer()
    capsules = body_capsules(rig)
    actor_ids = {pid for pid, _, _ in ACTORS}
    states = {pid: [] for pid in actor_ids}
    max_anchor_error = 0.0
    min_clearance = math.inf
    targets = {pid: _neutral_targets(rig, x) for pid, x, _ in ACTORS}
    for sample_index, frame in enumerate(frames):
        _require(isinstance(frame, dict), "Frame must be an object")
        _require(type(frame.get("frame")) is int and frame["frame"] == sample_index + 1,
                 "Frame numbers must be complete, consecutive and start at 1")
        people = frame.get("people")
        _require(isinstance(people, list) and len(people) == len(ACTORS), "Expected exactly three people per frame")
        _require(all(isinstance(p, dict) and isinstance(p.get("id"), str) for p in people), "Invalid person record")
        _require({p["id"] for p in people} == actor_ids, "Duplicate, missing or changed person identity")
        by_id = {person["id"]: person for person in people}
        for pid, x, start in ACTORS:
            person = by_id[pid]
            context = f"frame {sample_index + 1} {pid}"
            root = _vector(person.get("root_position"), 3, context + " root")
            weight = motion_weight(sample_index, start)
            _require(person.get("intent_label") == intent(weight), context + ": wrong intent label")
            rotations = person.get("local_rotations")
            expected = {f"{side}_{joint}": qx(sign * PEAK_DEGREES * weight)
                        for side in SIDES for joint, sign in (("ankle", -1), ("mtp", 1))}
            _require(isinstance(rotations, dict) and set(rotations) == set(expected), context + ": wrong articulated joints")
            for name, target in expected.items():
                q = _vector(rotations[name], 4, context + " " + name)
                _require(abs(sum(v * v for v in q) - 1.0) <= 1e-10, context + ": non-unit quaternion")
                error = min(math.dist(q, target), math.dist(q, tuple(-v for v in target)))
                _require(error <= 1e-10, context + ": rotations disagree with prescribed timing")
            positions, orientations = rig.forward(rotations, root)
            surface = evaluate_surface(positions, orientations, capsules)
            _require(len(positions) == 32 and len(surface["clearances"]) == 27, "Canonical body/surface contract changed")
            _require(abs(root[0] - x) <= TOLERANCE_M, context + ": actor X changed")
            error = _check_anchors(surface, targets[pid], context)
            max_anchor_error = max(max_anchor_error, error)
            min_clearance = min(min_clearance, surface["minimum_clearance"])
            _require(surface["minimum_clearance"] >= -TOLERANCE_M, context + ": floor penetration")
            for side in SIDES:
                for region in ("forefoot", "toe"):
                    clearance = surface["shoe_region_samples"][f"{side}_{region}"]["clearance"]
                    _require(abs(clearance) <= TOLERANCE_M, context + ": forefoot/toe lost floor contact")
                heel = surface["shoe_region_samples"][f"{side}_heel"]["clearance"]
                if weight == 0.0:
                    _require(abs(heel) <= TOLERANCE_M, context + ": flat heel not grounded")
                elif weight == 1.0:
                    _require(heel > 0.08, context + ": demi-pointe heel not elevated")
            states[pid].append({"root": root, "positions": positions, "surface": surface})
    reports = {}
    for pid, _, _ in ACTORS:
        samples = states[pid]
        roots = [sample["root"] for sample in samples]
        anchor_speed = 0.0
        minimum_changes = {}
        minimum_sets = {}
        for side in SIDES:
            for index in material_anchor_indices().values():
                anchor_speed = max(anchor_speed, _finite_difference_peak(
                    [s["surface"]["shoes"][side]["vertices"][index] for s in samples], 1))
            regions = dict(shoe_region_indices(RADIAL))
            regions["whole_shoe"] = tuple(range(len(samples[0]["surface"]["shoes"][side]["vertices"])))
            for name, indices in regions.items():
                sets = [_minimum_set(s["surface"]["shoes"][side]["vertices"], indices) for s in samples]
                key = f"{side}_{name}"
                minimum_changes[key] = _set_changes(sets)
                minimum_sets[key] = [list(value) for value in sorted(set(sets))]
        reports[pid] = {
            "root_range_m": {axis: [min(p[d] for p in roots), max(p[d] for p in roots)]
                             for d, axis in enumerate(("x", "y", "z"))},
            "maximum_root_step_m": max(math.dist(a, b) for a, b in zip(roots, roots[1:])),
            "maximum_root_speed_m_s": _finite_difference_peak(roots, 1),
            "maximum_root_acceleration_m_s2": _finite_difference_peak(roots, 2),
            "maximum_root_jerk_m_s3": _finite_difference_peak(roots, 3),
            "maximum_joint_speed_m_s": max(_finite_difference_peak([s["positions"][joint] for s in samples], 1) for joint in rig.order),
            "maximum_joint_acceleration_m_s2": max(_finite_difference_peak([s["positions"][joint] for s in samples], 2) for joint in rig.order),
            "maximum_material_anchor_speed_m_s": anchor_speed,
            "maximum_heel_clearance_m": max(s["surface"]["shoe_region_samples"][f"{side}_heel"]["clearance"] for s in samples for side in SIDES),
            "tied_minimum_set_changes": minimum_changes,
            "observed_tied_minimum_sets": minimum_sets,
        }
    return {
        "schema": "dancemotion.releve_math_report.v1", "motion_model": MODEL,
        "status": "MATH_VALIDATED_RENDER_AND_PLAYBACK_NOT_VALIDATED",
        "frame_count": FRAME_COUNT, "fps": FPS, "person_state_count": FRAME_COUNT * len(ACTORS),
        "timestamp_range_seconds": [0.0, (FRAME_COUNT - 1) / FPS],
        "encoded_video_duration_seconds": FRAME_COUNT / FPS,
        "minimum_active_surface_clearance_m": min_clearance,
        "maximum_material_anchor_drift_m": max_anchor_error,
        "numerical_tolerance_m": TOLERANCE_M,
        "derivative_method": "Forward differences over adjacent 1/fps sample intervals; Euclidean vector norms; acceleration/jerk use successive differences",
        "minimum_set_method": "All vertices within numerical_tolerance_m of the region minimum; switching is distinct from motion of a persistent material vertex",
        "actors": reports,
        "limitations": ["Geometrically anchored prescribed kinematics; no dynamics or balance validation",
                        "C2 ramp joins; jerk is not continuous at ramp/hold boundaries",
                        "No renderer, camera, video or local playback acceptance in this report",
                        "No observer, human motion or pretrained human-pose model is used"],
    }


def _write_json(path, value):
    """Replace this owned derived output only after JSON serialization succeeds."""
    encoded = json.dumps(value, indent=2, allow_nan=False) + "\n"
    for component in (path, *path.parents):
        if component == ROOT:
            break
        if component.is_symlink():
            raise ValueError(f"Refusing symlink output: {component}")
    path.resolve().relative_to(ROOT)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=path.name + ".", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(encoded)
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def main():
    clip = build_clip()
    report = analyze_clip(clip)
    manifest_path = ROOT / "data" / "releve_sequence.json"
    report_path = ROOT / "data" / "releve_sequence_math_report.json"
    _write_json(manifest_path, clip)
    _write_json(report_path, report)
    print("RELEVE_SEQUENCE_DATA_SUCCESS")
    print("96 frames at 24 fps; 3 persistent people; 4.0-second encoded duration")
    print("Minimum active-surface clearance (m):", report["minimum_active_surface_clearance_m"])
    print("Maximum material-anchor drift (m):", report["maximum_material_anchor_drift_m"])
    print("Wrote:", manifest_path)
    print("Wrote:", report_path)
    print("Prescribed kinematics only. Rendering and local playback still require validation.")


if __name__ == "__main__":
    main()
