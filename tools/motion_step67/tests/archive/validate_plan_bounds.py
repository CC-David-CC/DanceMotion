#!/usr/bin/env python3
"""Validate actual Step67 source plans and conservative camera bounds.

This directly exercises the proposed planner/compiler with genuine staged input
files. It does not claim an installed migration, Blender render or native physics
run. Camera frustum measurements use every saved source sample, never a retimed
or averaged trajectory; continuous swept-time clearance is outside this check.
"""
from __future__ import annotations

import gzip
import hashlib
import importlib
import importlib.util
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
PACKAGE = WORKSPACE / "work/step67_package"
PROJECT = WORKSPACE / "work/step67_test_project"
COMPILER = WORKSPACE / "work/step67_lineage_design/recorded_motion.py"
EXPECTED_COMPILER = "f5f07e285c74b41fa6c6caf92e833982173f7e20eefed854dc1e9eba89f0c570"
SELECTION = WORKSPACE / "work/step66_return_motion_audit/atlas_frame_candidates.json"
EXPECTED_SELECTION = "756572483e2918fdeb2b4c8d6d743104bf026b77947e2921af90c6b03df67e54"
EXPECTED_FRAMES = {"synchronous": [1, 251, 351, 551, 901, 1401],
                   "cross_phase": [1, 351, 412, 551, 901, 1401]}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save_new(name, value):
    with (HERE / name).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


class RefuseNative:
    def find_spec(self, fullname, *args):
        if fullname in ("mujoco", "bpy") or fullname.startswith(("mujoco.", "bpy.")):
            raise AssertionError("This plan/bounds check must not import a native engine")


def independent_bounds(positions, surface, capsules):
    """Full endpoint-radius capsule envelopes plus all rendered shoe vertices."""
    lower = np.full(3, np.inf); upper = np.full(3, -np.inf)
    for capsule in capsules:
        for joint in (capsule.start, capsule.end):
            point = np.asarray(positions[joint], dtype=float)
            lower = np.minimum(lower, point - capsule.radius)
            upper = np.maximum(upper, point + capsule.radius)
    for shoe in surface["shoes"].values():
        vertices = np.asarray(shoe["vertices"], dtype=float)
        lower = np.minimum(lower, vertices.min(axis=0))
        upper = np.maximum(upper, vertices.max(axis=0))
    return lower, upper


def independent_project(points, signature):
    matrix = np.asarray(signature["matrix_world"], dtype=float)
    inverse = np.linalg.inv(matrix)
    local = np.asarray(points) @ inverse[:3, :3].T + inverse[:3, 3]
    depth = -local[:, 2]
    require(np.all(depth > 0), "A bound is behind a camera")
    width, height = signature["resolution"]
    focal = width * signature["lens"] / signature["sensor_width"]
    pixels = np.column_stack((width / 2 + focal * local[:, 0] / depth,
                              height / 2 - focal * local[:, 1] / depth))
    return pixels, depth


def main():
    started = time.perf_counter()
    sys.dont_write_bytecode = True
    sys.meta_path.insert(0, RefuseNative())
    require(sha(COMPILER) == EXPECTED_COMPILER, "Compiler payload changed")
    require(sha(SELECTION) == EXPECTED_SELECTION and (PACKAGE / "selection.json").read_bytes() == SELECTION.read_bytes(),
            "Frozen measured selections changed")
    for directory in reversed((PACKAGE, PROJECT / "src", PROJECT / "tools/capture_step40", PROJECT / "tools/mujoco_step66")):
        sys.path.insert(0, str(directory))
    spec = importlib.util.spec_from_file_location("recorded_motion", COMPILER)
    recorded = importlib.util.module_from_spec(spec)
    sys.modules["recorded_motion"] = recorded
    spec.loader.exec_module(recorded)
    import dm67_common as planner
    modules = {"recorded_motion": recorded}
    for name in ("capture_core", "capture_cameras", "box_stage", "dm66_results"):
        modules[name] = importlib.import_module(name)
    from inspection_scene import evaluate_pose
    from kinematics import make_dancer
    from surface_geometry import body_capsules
    watched = {
        PACKAGE / "dm67_common.py", PACKAGE / "dm67_io.py", PACKAGE / "selection.json", COMPILER,
        PROJECT / "data/mujoco_step66/report.json", PROJECT / "data/mujoco_step50/report.json",
        PROJECT / "data/physics_step52_inspection_report.json", PROJECT / "data/phrase_step33.json",
    }
    for module in tuple(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if filename:
            path = Path(filename).resolve()
            if path.suffix == ".py" and (path.is_relative_to(PROJECT) or path.is_relative_to(PACKAGE)):
                watched.add(path)
    before = {path: path.read_bytes() for path in watched}
    plan, compiled = planner.build_plan(PROJECT, modules)
    require(plan["expected_images"] == 60 and plan["expected_unique_timestamped_joint_targets"] == 384
            and plan["expected_image_joint_projection_checks"] == 1920,
            "Bounded atlas accounting differs")
    require(plan["camera_order"] == ["room_NE", "room_NW", "room_SW", "room_SE", "camera_sweep_001"]
            and plan["presentation_fps"] is None and plan["new_simulation_steps"] == 0
            and plan["learned_inference"] is False and plan["split_assignment"] == "unassigned",
            "Plan scope changed")
    require(plan["source_report_sha256"] == read(WORKSPACE / "work/step66_return_motion_audit/motion_audit.json")["publication"]["report_sha256"],
            "Planner used a different Step66 report")
    base = read(PROJECT / planner.BASE_INSPECTION)
    rig = make_dancer(); capsules = body_capsules(rig)
    audit = {"schema": "dancemotion.step67.actual_source_camera_bounds.v1", "scope": __doc__,
             "installed_module_binding_exercised": False, "proposed_compiler_sha256": EXPECTED_COMPILER,
             "selection_sha256": EXPECTED_SELECTION, "native_steps": 0, "rendered_images": 0, "cases": {}}
    total_box_checks = total_joint_checks = 0
    for case in plan["cases"]:
        name = case["name"]; clip, receipt = compiled[name]
        require(case["selected_source_frames"] == EXPECTED_FRAMES[name], "Selected original frames differ")
        require(len(clip["frames"]) == 1401 and receipt["person_count"] == 1, "Compiled source shape changed")
        trial = next(t for t in read(PROJECT / planner.SOURCE_REPORT)["trials"] if t["label"] == case["trial"])
        canonical_path = PROJECT / "data/mujoco_step66" / trial["canonical_file"]
        raw = canonical_path.read_bytes(); watched.add(canonical_path); before[canonical_path] = raw
        require(hashlib.sha256(raw).hexdigest() == case["source_recording"]["canonical_sha256"], "Canonical source differs")
        original = [json.loads(row) for row in gzip.decompress(raw).splitlines()]
        for i, (frame, row) in enumerate(zip(clip["frames"], original)):
            source = row["person"]
            person = frame["people"][0]
            require(frame["frame"] == i + 1 and frame["time_seconds"] == row["time_seconds"]
                    and person["id"] == "dancer_001"
                    and person["root_position"] == source["root_position"]
                    and person["local_rotations"] == source["local_rotations"],
                    "Compile changed an actual pose or time")
        moving = case["moving_camera"]
        require(moving["trajectory"]["target_m"] == [0., 0., 1.]
                and moving["trajectory"]["knots"] == [
                    {"time_seconds": original[0]["time_seconds"], "location_m": [-2., -4.5, 1.3]},
                    {"time_seconds": original[-1]["time_seconds"], "location_m": [2., -4.5, 1.3]}],
                "Prescribed world-space camera path changed")
        expected_optics = {key: value for key, value in base["fixed_cameras"]["room_NE"].items() if key != "matrix_world"}
        require(moving["optics"] == expected_optics, "Moving camera changed the accepted optics")
        bundle = {"clip": clip, "report": base, "camera_request": {
            "schema": modules["capture_cameras"].DOMAIN_SCHEMA,
            "camera_order": plan["camera_order"], "added_cameras": [moving],
            "framing_requirements": {planner.MOVING: .03},
        }}
        cameras = {camera: {"minimum_normalized_margin": 1., "minimum_depth_m": float("inf"),
                            "maximum_depth_m": 0., "minimum_camera_room_clearance_m": float("inf"),
                            "minimum_camera_to_body_box_clearance_m": float("inf"), "box_corner_checks": 0}
                   for camera in plan["camera_order"]}
        max_core_discrepancy = max_bound_discrepancy = 0.
        selected = set(case["selected_source_frames"])
        selected_camera_samples = {}
        for frame in clip["frames"]:
            positions, surface = evaluate_pose(rig, capsules, frame["people"][0])
            lower, upper = independent_bounds(positions, surface, capsules)
            old_lower, old_upper = modules["box_stage"].surface_box(positions, surface, capsules)
            max_bound_discrepancy = max(max_bound_discrepancy, float(np.max(abs(lower - old_lower))), float(np.max(abs(upper - old_upper))))
            corners = np.array(list(itertools.product(*zip(lower, upper))))
            for camera in plan["camera_order"]:
                signature = modules["capture_cameras"].planned_signature(bundle, frame, camera)
                pixels, depths = independent_project(corners, signature)
                width, height = signature["resolution"]
                margins = np.minimum.reduce((pixels[:, 0] / width, 1 - pixels[:, 0] / width,
                                             pixels[:, 1] / height, 1 - pixels[:, 1] / height))
                near, far = signature["clip"]
                minimum = float(np.min(margins))
                require(minimum > (.03 if camera == planner.MOVING else .05)
                        and np.min(depths) > near and np.max(depths) < far,
                        "Independent full-body viewport/clip containment failed")
                current = cameras[camera]
                if minimum < current["minimum_normalized_margin"]:
                    current["minimum_normalized_margin"] = minimum
                    current["margin_witness"] = {"source_frame": frame["frame"], "native_time_s": frame["time_seconds"]}
                current["minimum_depth_m"] = min(current["minimum_depth_m"], float(np.min(depths)))
                current["maximum_depth_m"] = max(current["maximum_depth_m"], float(np.max(depths)))
                current["box_corner_checks"] += 8; total_box_checks += 8
                location = np.asarray(signature["matrix_world"], dtype=float)[:3, 3]
                room_w, room_d, room_h = clip["stage"]["room"]["interior_m"]
                room_gap = float(min(room_w / 2 - abs(location[0]), room_d / 2 - abs(location[1]), location[2], room_h - location[2]))
                body_gap = float(np.linalg.norm(np.maximum.reduce((lower - location, np.zeros(3), location - upper))))
                require(min(room_gap, body_gap) >= .20, "Independent camera clearance failed")
                current["minimum_camera_room_clearance_m"] = min(current["minimum_camera_room_clearance_m"], room_gap)
                current["minimum_camera_to_body_box_clearance_m"] = min(current["minimum_camera_to_body_box_clearance_m"], body_gap)
                if frame["frame"] in selected:
                    points = np.array([positions[joint] for joint in rig.order])
                    joint_pixels, _ = independent_project(points, signature)
                    calibration = modules["capture_core"].calibration(signature)
                    existing = np.array([modules["capture_core"].project(point.tolist(), calibration)["pixel_xy"] for point in points])
                    max_core_discrepancy = max(max_core_discrepancy, float(np.max(abs(existing - joint_pixels))))
                    total_joint_checks += len(points)
                    selected_camera_samples.setdefault(str(frame["frame"]), {})[camera] = {
                        "native_time_s": frame["time_seconds"], "camera_location_m": location.tolist(),
                        "conservative_body_pixel_bounds": [pixels.min(axis=0).tolist(), pixels.max(axis=0).tolist()],
                    }
        require(max_bound_discrepancy == 0 and max_core_discrepancy < 1e-9, "Independent projection/bounds cross-check differs")
        audit["cases"][name] = {"source_trial": case["trial"], "canonical_sha256": trial["canonical_sha256"],
            "source_states_checked": 1401, "selected_source_frames": case["selected_source_frames"],
            "selected_original_timestamps_s": case["selected_timestamps_seconds"],
            "native_pose_and_clock_fidelity": True, "cameras": cameras,
            "maximum_bounds_discrepancy_m": max_bound_discrepancy,
            "maximum_selected_joint_projection_discrepancy_px": max_core_discrepancy,
            "selected_camera_samples": selected_camera_samples,
            "shared_fixed_camera_geometry": case["full_source_geometry"],
            "shared_moving_camera_geometry": case["moving_camera_path_geometry"]}
        print("STEP67_INDEPENDENT_SOURCE_CAMERA_BOUNDS_VERIFIED", name, flush=True)
    require(total_box_checks == 112080 and total_joint_checks == 1920, "Coverage total differs")
    require(all(path.read_bytes() == raw for path, raw in before.items()), "Input changed during validation")
    audit.update({"status": "STEP67_ACTUAL_SOURCE_PLAN_AND_CAMERA_BOUNDS_VERIFIED",
                  "conservative_box_corner_projection_checks": total_box_checks,
                  "selected_joint_projection_crosschecks": total_joint_checks,
                  "inputs_unchanged": True,
                  "source_sha256": {str(path.relative_to(WORKSPACE)): hashlib.sha256(raw).hexdigest() for path, raw in sorted(before.items())},
                  "native_engine_imported": "bpy" in sys.modules or "mujoco" in sys.modules,
                  "script_sha256": sha(Path(__file__)), "elapsed_seconds": time.perf_counter() - started,
                  "limitations": [
                      "Pure proposed-payload functional check; package installation/binding is a separate test.",
                      "Conservative full-body bounds are checked at every saved source timestamp, not at unsaved intermediate times.",
                      "Fixed camera matrices come from prior native inspection; moving matrices remain prescribed ideal poses until native capture verifies them.",
                      "Viewport containment does not measure anatomical visibility or detect joints from image pixels.",
                      "No rendering, physics simulation, retiming, pose editing, camera fitting, learned inference or split promotion occurred.",
                  ]})
    save_new("actual_source_plan.json", plan)
    save_new("camera_bounds_validation.json", audit)
    print(audit["status"], flush=True)


if __name__ == "__main__":
    main()
