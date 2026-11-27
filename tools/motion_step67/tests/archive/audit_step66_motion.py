#!/usr/bin/env python3
"""Read-only audit of the real Step66 return; never integrates native motion.

Reported dense-state measurements remain labeled as reported. Calculations here
use complete returned 100 Hz canonical recordings and native-row review subsets.
No pose, timestamp, trajectory, camera, or rate pair is averaged or rewritten.
"""
from __future__ import annotations

import copy
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
ARCHIVE = WORKSPACE / "upload/mujoco_step66_return.zip"
PROJECT = WORKSPACE / "work/step66_physics_project"
PRIOR_DIR = WORKSPACE / "work/step66_recovered/mujoco_step50_return"
EXPECTED_PRIOR = "70eb372f6cd85dd814775eee3bdd7b6f92827b76006a122414aeb5c38c155bd9"
EXPECTED_ARCHIVE = "a5db68c624308370162decbeb35c12eb2cef5c71f5e1dd7fd001ec6657976760"
KEYS = ("regression_left", "synchronous_arms", "cross_phase_arms")
RATES = (("1000hz", .001), ("2000hz", .0005))
ARM_JOINTS = ("left_shoulder", "left_elbow", "right_shoulder", "right_elbow")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def strict(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, "Duplicate key: " + key)
            result[key] = value
        return result
    def invalid(value):
        raise ValueError("Nonfinite JSON token: " + value)
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=invalid)


def rows(raw):
    return [strict(line) for line in gzip.decompress(raw).splitlines()]


def publish(name, value):
    with (HERE / name).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


class RefuseNative:
    def find_spec(self, name, *args):
        if name == "mujoco" or name.startswith("mujoco."):
            raise AssertionError("No native engine is used in this return audit")


def quaternion_distances(a, b):
    """SO(3) shortest geodesics; both operands have final dimension four.

    Use sign-invariant quaternion chord lengths to retain exact zero when the
    inputs agree, including antipodal representations. Inputs are measurement
    arrays normalized from the recorded numbers; source bytes are untouched.
    """
    minus = np.sum((a - b) ** 2, axis=-1)
    plus = np.sum((a + b) ** 2, axis=-1)
    return np.degrees(4 * np.arctan2(np.sqrt(np.minimum(minus, plus)),
                                   np.sqrt(np.maximum(minus, plus))))


def pose_arrays(record, rig):
    times = np.array([row["time_seconds"] for row in record], dtype=float)
    q = np.array([[row["person"]["local_rotations"][joint] for joint in rig.order]
                  for row in record], dtype=float)
    roots = np.array([row["person"]["root_position"] for row in record], dtype=float)
    require(times.shape == (1401,) and q.shape == (1401, len(rig.order), 4)
            and roots.shape == (1401, 3), "Canonical shape changed")
    require(np.isfinite(times).all() and np.isfinite(q).all() and np.isfinite(roots).all(),
            "Nonfinite canonical state")
    require((np.diff(times) > 0).all(), "Canonical clock is not increasing")
    for row in record:
        require(set(row) == {"time_seconds", "person"}, "Canonical row schema changed")
        person = row["person"]
        require(person["id"] == "physics_dancer_001"
                and set(person["local_rotations"]) == set(rig.order), "Canonical actor/joints differ")
    norms = np.linalg.norm(q, axis=-1)
    require(np.all(norms > 1e-12), "Zero quaternion")
    positions = []
    for row in record:
        person = row["person"]
        xyz, _ = rig.forward(person["local_rotations"], person["root_position"])
        positions.append([xyz[joint] for joint in rig.order])
    return {"time": times, "q": q / norms[..., None], "root": roots,
            "world": np.array(positions), "maximum_quaternion_norm_residual": float(np.max(abs(norms - 1))),
            "rows": record}


def direct_comparison(a, b, names, clock_scope):
    require(a["q"].shape == b["q"].shape, "Comparison layouts differ")
    angle = quaternion_distances(a["q"], b["q"])
    position = np.linalg.norm(a["world"] - b["world"], axis=-1)
    roots = np.linalg.norm(a["root"] - b["root"], axis=-1)
    i, j = np.unravel_index(int(np.argmax(angle)), angle.shape)
    pi, pj = np.unravel_index(int(np.argmax(position)), position.shape)
    return {
        "scope": clock_scope,
        "paired_rows": len(a["time"]),
        "rows_with_exactly_equal_native_timestamps": int(np.sum(a["time"] == b["time"])),
        "maximum_native_time_difference_s": float(np.max(abs(a["time"] - b["time"]))),
        "maximum_local_joint_rotation_difference_deg": float(angle[i, j]),
        "rotation_witness": {"source_frame": int(i + 1), "joint": names[j],
                             "first_native_time_s": float(a["time"][i]), "second_native_time_s": float(b["time"][i])},
        "maximum_world_joint_position_difference_m": float(position[pi, pj]),
        "position_witness": {"source_frame": int(pi + 1), "joint": names[pj]},
        "maximum_root_position_difference_m": float(np.max(roots)),
        "maximum_after_nominal_half_second_local_rotation_difference_deg": float(np.max(angle[50:])),
        "maximum_after_nominal_half_second_world_joint_difference_m": float(np.max(position[50:])),
    }


def nearest_previous(candidate, previous, joints, all_names):
    """Nearest sampled achieved configuration, allowing different source times."""
    indices = [all_names.index(joint) for joint in joints]
    target = candidate["q"][:, indices]
    old_names = tuple(previous)
    corpus = np.concatenate([previous[name]["q"][:, indices] for name in old_names])
    values = np.empty(len(target)); neighbors = np.empty(len(target), dtype=int)
    for start in range(0, len(target), 24):
        local = target[start:start + 24]
        distances = quaternion_distances(local[:, None], corpus[None])
        worst_joint = np.max(distances, axis=-1)
        chosen = np.argmin(worst_joint, axis=1)
        values[start:start + len(local)] = worst_joint[np.arange(len(local)), chosen]
        neighbors[start:start + len(local)] = chosen
    witness = int(np.argmax(values)); old_index = int(neighbors[witness])
    old_name, old_row = old_names[old_index // 1401], old_index % 1401
    joint_distances = quaternion_distances(target[witness], corpus[old_index])
    result = {
        "metric": "Minimum over every preceding same-rate canonical sample of the maximum local quaternion geodesic across the 12 commanded joints.",
        "scope": "Achieved sampled configurations only; no continuous-path distance, retiming, statistical independence or general motion coverage claim.",
        "source_samples": 1401, "preceding_samples": len(corpus), "commanded_joints": joints,
        "maximum_nearest_preceding_difference_deg": float(values[witness]),
        "samples_more_than_5deg_from_every_preceding_sample": int(np.sum(values > 5)),
        "samples_more_than_10deg_from_every_preceding_sample": int(np.sum(values > 10)),
        "witness": {
            "candidate_source_frame": witness + 1,
            "candidate_native_time_s": float(candidate["time"][witness]),
            "nearest_preceding_trial": old_name, "nearest_preceding_source_frame": old_row + 1,
            "nearest_preceding_native_time_s": float(previous[old_name]["time"][old_row]),
            "limiting_joint": joints[int(np.argmax(joint_distances))],
        },
    }
    return result, values


def main():
    started = time.perf_counter()
    sys.dont_write_bytecode = True
    sys.meta_path.insert(0, RefuseNative())
    sys.path.insert(0, str(PROJECT / "tools/mujoco_step50"))
    import whole_checkpoint as wc
    runtime = wc.bind_runtime(PROJECT)
    sys.path.insert(0, str(WORKSPACE / "work/step66_package"))
    import dm66_reference as design
    prior_raw = (PRIOR_DIR / "report.json").read_bytes()
    require(digest(prior_raw) == EXPECTED_PRIOR, "Prior report differs")
    prior = strict(prior_raw)
    old_trials = {trial["label"]: trial for trial in prior["trials"]}
    archive_raw = ARCHIVE.read_bytes()
    require(digest(archive_raw) == EXPECTED_ARCHIVE, "Uploaded ZIP differs")
    output = {"schema": "dancemotion.step66.return_motion_audit.v1",
              "scope": __doc__, "archive_sha256": EXPECTED_ARCHIVE, "prior_report_sha256": EXPECTED_PRIOR,
              "native_steps": 0, "reported_dense_metrics_independently_recomputed": False}
    arrays = {}; novelty_values = {}
    record_dir = HERE / "recordings"
    record_dir.mkdir(exist_ok=False)
    with ZipFile(ARCHIVE) as archive:
        require(archive.testzip() is None, "Archive CRC failure")
        names = archive.namelist()
        require(len(set(names)) == len(names), "Duplicate archive members")
        manifest = strict(archive.read("return_manifest.json"))
        require(not manifest["execution_failed"] and not manifest["publication_integrity_errors"],
                "Return packet declares a failure")
        require(set(manifest["files"]) == set(names) - {"return_manifest.json"}, "Manifest coverage differs")
        for name, entry in manifest["files"].items():
            raw = archive.read(name)
            require(digest(raw) == entry["sha256"] and len(raw) == entry["bytes"], "Return bytes differ: " + name)
        report = strict(archive.read("data/mujoco_step66/report.json"))
        require(report["parent_report_sha256"] == EXPECTED_PRIOR, "Wrong parent report")
        require(report["simulation_steps"] == 126000 and report["inputs_unchanged"] is True, "Execution accounting differs")
        require(report["plan"]["references"] == design.references(prior), "Executed target plans differ")
        expected_labels = [key + "_" + suffix for key in KEYS for suffix, _ in RATES]
        require([t["label"] for t in report["trials"]] == expected_labels, "Trial coverage differs")
        require(digest(archive.read("data/mujoco_step66/actuated_model.xml")) == report["model_sha256"]
                == prior["model_sha256"], "Mechanical model changed")
        for key in ("controller", "numerical_solver", "original_joint_contact_limits", "lower_body_limits"):
            require(report["plan"][key] == prior["plan"][key], "Scientific configuration changed: " + key)
        source_modules = [runtime.rig.__class__.__module__, "joint_timeline", "timeline_metrics", "lower_metrics",
                          "qualify_self_contact", "physical_profile", "upper_phrase", "surface_geometry"]
        verified_sources = {}
        for name in source_modules:
            path = Path(sys.modules[name].__file__).resolve()
            relative = path.relative_to(PROJECT).as_posix()
            actual = digest(path.read_bytes())
            require(actual == report["input_sha256"][relative], "Audit source differs from native run: " + relative)
            verified_sources[relative] = actual
        output["verified_calculation_sources"] = verified_sources
        policy_raw = (PROJECT / "data/mujoco_step37/collision_policy.json").read_bytes()
        require(digest(policy_raw) == report["input_sha256"]["data/mujoco_step37/collision_policy.json"], "Collision scope differs")
        policy = strict(policy_raw)
        output["publication"] = {"member_count": len(names), "all_manifest_bytes_and_hashes_verified": True,
                                 "report_sha256": digest(archive.read("data/mujoco_step66/report.json")),
                                 "elapsed_seconds_reported": report["elapsed_seconds"], "simulation_steps_reported": report["simulation_steps"]}
        output["trials"] = {}
        for trial in report["trials"]:
            label = trial["label"]; dt = trial["timestep_s"]; stride = round(.01 / dt)
            print("AUDIT_CANONICAL", label, flush=True)
            require(trial["completed"] is True and trial["motion_verdict"]["passed"] is True
                    and all(trial["motion_verdict"]["checks"].values()) and not trial["motion_verdict"]["failed_checks"],
                    "Trial not qualified")
            require(trial["integration_steps"] == round(14 / dt) and trial["trace_samples"] == round(14 / dt) + 1
                    and trial["canonical_samples"] == 1401, "Trial native/canonical coverage differs")
            require(set(trial["motion_verdict"]["checks"]) == set(old_trials["whole_left_1000hz"]["motion_verdict"]["checks"]),
                    "Motion requirement inventory changed")
            require(strict(archive.read("data/mujoco_step66/" + label + "_evaluation.json")) == trial,
                    "Evaluation differs from master report")
            summary = strict(archive.read("data/mujoco_step66/" + label + "_summary.json"))
            require(all(trial[key] == value for key, value in summary.items()), "Native summary fields differ")
            raw = archive.read("data/mujoco_step66/" + trial["canonical_file"])
            require(digest(raw) == trial["canonical_sha256"], "Canonical receipt hash differs")
            with (record_dir / trial["canonical_file"]).open("xb") as stream:
                stream.write(raw)
            record = rows(raw); data = pose_arrays(record, runtime.rig); arrays[label] = data
            require(data["time"][0] == 0 and data["time"][-1] == trial["duration_s"], "Canonical endpoints differ")
            clock_error = float(np.max(abs(data["time"] - np.arange(1401) / 100)))
            require(clock_error < 1e-8, "Canonical nominal index coverage differs")
            require(data["maximum_quaternion_norm_residual"] < 1e-12, "Quaternion norm changed")
            require(record[-1]["person"] == trial["final_canonical_state"], "Final canonical receipt differs")
            coverage = {}
            for kind in ("diagnostic_trace", "controller_trace"):
                entry = trial[kind]
                review_name = entry["file"].removesuffix(".jsonl.gz") + "_review_100hz.jsonl.gz"
                path = "data/mujoco_step66/" + review_name
                review = rows(archive.read(path)); mr = manifest["files"][path]
                require(len(review) == 1401 and [row["integration_index"] for row in review] == list(range(0, trial["integration_steps"] + 1, stride)),
                        "Review retained indices differ")
                require([row["time_seconds"] for row in review] == [row["time_seconds"] for row in record],
                        "Review and canonical native clocks disagree")
                require(entry["states"] == trial["trace_samples"] == mr["source_samples"]
                        and mr["selected_samples"] == 1401 and mr["native_stride"] == stride
                        and mr["source_sha256"] == entry["sha256"] and mr["original_timestamps_and_indices_retained"] is True,
                        "Review lineage metadata differs")
                if kind == "diagnostic_trace":
                    require(all(row["nominal_time_seconds"] == row["integration_index"] * dt for row in review),
                            "Explicit nominal review clock differs")
                    sampled = {"maximum_root_tilt_deg": max(row["root_tilt_deg"] for row in review),
                               "minimum_pelvis_z_m": min(row["pelvis_z_m"] for row in review),
                               "no_floor_contact_samples_after_half_second": sum(row["active_floor_contacts"] == 0 for row in review if row["nominal_time_seconds"] >= .5)}
                else:
                    require(all(row["no_external_force_injection"] is True for row in review), "External-force proposal flag differs")
                    sampled = {"maximum_normalized_kkt_residual": max(row["normalized_kkt_residual"] for row in review),
                               "maximum_equation_residual_N_or_Nm": max(row["equation_residual_max_N_or_Nm"] for row in review),
                               "maximum_motor_output_error_Nm": max(row["motor_output_error_max_Nm"] for row in review)}
                coverage[kind] = {"returned_rows": len(review), "native_stride": stride,
                                  "native_indices_and_timestamps_retained": True, "sampled_extrema_only": sampled}
            for key in ("motion_metrics", "lower_body_metrics", "controller_metrics", "fall_events", "self_contact_observations"):
                field = {"motion_metrics": "samples_recomputed", "lower_body_metrics": "states_checked",
                         "controller_metrics": "states", "fall_events": "states_observed", "self_contact_observations": "states_checked"}[key]
                require(trial[key][field] == trial["trace_samples"], "Dense reported metric coverage differs: " + key)
            independent = runtime.q37.audit_canonical(record_dir, trial, runtime.rig, runtime.upper,
                                                       runtime.surface, policy, runtime.bridge)
            require(independent == trial["independent_clearance"], "Recomputed canonical clearance differs")
            mm = trial["motion_metrics"]; lm = trial["lower_body_metrics"]; cm = trial["controller_metrics"]
            active_joint = max(mm["active_per_joint_rms_deg"], key=mm["active_per_joint_rms_deg"].get)
            output["trials"][label] = {
                "canonical_sha256": trial["canonical_sha256"], "canonical_rows": 1401,
                "reported_native_states": trial["trace_samples"], "native_timestep_s": dt,
                "actual_final_time_s": trial["duration_s"], "maximum_native_minus_nominal_time_s": clock_error,
                "maximum_quaternion_norm_residual": data["maximum_quaternion_norm_residual"],
                "all_32_existing_motion_checks_reported_pass": len(trial["motion_verdict"]["checks"]) == 32,
                "review_coverage": coverage, "canonical_clearance_recomputed_exactly": independent,
                "reported_dense_metrics": {
                    "maximum_joint_tracking_error_deg": mm["maximum_joint_error_deg"],
                    "worst_active_joint_rms_deg": mm["active_per_joint_rms_deg"][active_joint], "worst_active_joint": active_joint,
                    "maximum_root_tilt_deg": mm["maximum_root_tilt_deg"],
                    "foot_landmark_drift_after_half_second_m": trial["foot_landmark_drift_after_half_second_m"],
                    "minimum_native_contact_distance_m": trial["minimum_contact_distance_m"],
                    "maximum_joint_limit_excess_deg": trial["maximum_limit_excess_deg"],
                    "minimum_self_gap_capped_m": trial["self_contact_observations"]["minimum_gap_capped_m"],
                    "measured_bend_descent_m": lm["measured_bend_descent_m"],
                    "ideal_bend_descent_m": lm["ideal_pelvis_drop_m"],
                    "leg_height_tracking_rms_m": lm["leg_height_tracking_rms_m"],
                    "maximum_normalized_kkt_residual": cm["maximum_normalized_kkt_residual"],
                    "maximum_equation_residual_N_or_Nm": cm["maximum_equation_residual_N_or_Nm"],
                    "maximum_motor_limit_fraction": cm["maximum_motor_limit_fraction"],
                    "fall_detected": trial["fall_events"]["fall_detected"],
                    "saturation_fraction": mm["saturation_fraction"],
                    "nonsole_support_samples": trial["nonsole_support_samples"],
                    "samples_without_floor_contact_after_settling": mm["samples_without_floor_contact_after_settling"],
                    "pose_assignments_after_initialization": trial["pose_assignments_after_initialization"],
                    "external_forces_or_root_actuators": trial["external_forces_or_root_actuators"],
                },
            }
            if label.startswith("regression_left_"):
                suffix = label.removeprefix("regression_left_")
                old = old_trials["whole_left_" + suffix]
                old_raw = (PRIOR_DIR / old["canonical_file"]).read_bytes()
                prefix = trial["prefix_reproduction"]
                require(raw == old_raw and trial["motion_verdict"] == old["motion_verdict"], "Regression canonical/verdict differs")
                require(prefix["passed"] is True and prefix["all_compared_values_exactly_equal"] is True
                        and prefix["states_checked"] == prefix["required_states"] == trial["trace_samples"]
                        and all(value == 0 for value in prefix["maximum_absolute_differences"].values()),
                        "Dense prefix reproduction report differs")
                old_reviews = {}
                for kind in ("observations", "controller"):
                    new_raw = archive.read("data/mujoco_step66/" + label + "_" + kind + "_review_100hz.jsonl.gz")
                    old_review = (PRIOR_DIR / ("whole_left_" + suffix + "_" + kind + "_review_100hz.jsonl.gz")).read_bytes()
                    old_reviews[kind] = {"compressed_bytes_equal": new_raw == old_review,
                                         "decompressed_native_rows_equal": gzip.decompress(new_raw) == gzip.decompress(old_review)}
                output["trials"][label]["regression"] = {"reported_dense_prefix": prefix,
                    "canonical_bytes_equal_accepted_parent": True, "returned_review_comparisons": old_reviews,
                    "scope": "Dense prefix equality is reported by the native runner; returned canonical/review bytes are independently compared here. Full new dense streams were not included in this ZIP."}
        output["lineage"] = strict(archive.read("data/mujoco_step66/lineage.json"))
        require(output["lineage"]["split_assignment"] == "unassigned"
                and all(row["split_assignment"] == "unassigned" and row["approved_as_training_data"] is False for row in output["lineage"]["records"]),
                "Lineage promotion occurred")
    # Load both accepted schedules at each rate, retaining their actual clocks.
    for suffix, _ in RATES:
        for side in ("left", "right"):
            label = "whole_" + side + "_" + suffix; trial = old_trials[label]
            raw = (PRIOR_DIR / trial["canonical_file"]).read_bytes()
            require(digest(raw) == trial["canonical_sha256"], "Preceding recording changed")
            arrays[label] = pose_arrays(rows(raw), runtime.rig)
    output["same_rate_same_native_time_comparisons"] = {}
    output["paired_rate_nominal_index_comparisons"] = {}
    output["nearest_preceding_sampled_configuration"] = {}
    moving_joints = list(report["plan"]["references"]["regression_left"]["tracks"])
    for key in KEYS:
        output["paired_rate_nominal_index_comparisons"][key] = direct_comparison(
            arrays[key + "_1000hz"], arrays[key + "_2000hz"], runtime.rig.order,
            "Direct comparison of corresponding canonical row indices (nominal 100 Hz samples). Actual native timestamps retained and their differences reported; no interpolation, averaging, clock replacement or convergence-order estimate.")
    for key in KEYS[1:]:
        for suffix, _ in RATES:
            label = key + "_" + suffix
            preceding = {"whole_" + side + "_" + suffix: arrays["whole_" + side + "_" + suffix] for side in ("left", "right")}
            for old_name, old_data in preceding.items():
                require(np.array_equal(arrays[label]["time"], old_data["time"]), "Same-rate clocks differ")
                output["same_rate_same_native_time_comparisons"][label + "__vs__" + old_name] = direct_comparison(
                    arrays[label], old_data, runtime.rig.order,
                    "Direct corresponding-row comparison; all actual native timestamps are exactly equal for this same-rate pair.")
            print("AUDIT_ACHIEVED_NOVELTY", label, flush=True)
            result, values = nearest_previous(arrays[label], preceding, moving_joints, runtime.rig.order)
            output["nearest_preceding_sampled_configuration"][label] = result
            novelty_values[label] = values
    # Keep all selection measurements on the original 1 kHz witness stream.
    atlas = {}
    for key in KEYS[1:]:
        label = key + "_1000hz"; data = arrays[label]
        peak = int(np.argmax(novelty_values[label]))
        selected = sorted(set((0, 350, peak, 550, 900, 1400)))
        selections = []
        for index in selected:
            person = data["rows"][index]["person"]
            observed = runtime.lm.observed_pose(runtime.rig, person)
            relative, _ = runtime.tm.relative_rotation(runtime.rig, person, "pelvis", "chest")
            signed = {joint: runtime.jt.rotation_component_deg(person["local_rotations"][joint],
                      report["plan"]["references"][key]["tracks"][joint]["axis"]) for joint in ARM_JOINTS}
            selections.append({
                "source_frame": index + 1, "canonical_row_index_zero_based": index,
                "native_integration_index": index * 10, "actual_native_time_s": float(data["time"][index]),
                "nominal_time_s_for_index_description_only": index / 100,
                "nearest_preceding_sampled_configuration_deg": float(novelty_values[label][index]),
                "achieved_arm_rotation_vector_components_deg": signed,
                "achieved_chest_relative_to_pelvis_heading_deg": runtime.jt.heading_deg(relative),
                "achieved_leg_height_m": observed["leg_height_m"],
                "selection_reason": "Maximum nearest-preceding sampled pose difference" if index == peak else
                    {0: "Recorded initial state", 350: "Positive torso turn with early arm coordination", 550: "Bent-leg hold and shoulder coordination", 900: "Negative torso turn and arm return", 1400: "Recorded final recovery state"}[index],
            })
        atlas[key] = {"source_trial": label,
                      "canonical_sha256": next(t["canonical_sha256"] for t in report["trials"] if t["label"] == label),
                      "frame_convention": "Source canonical row index + 1; confirm against the existing importer. No new clock or pose is generated.",
                      "selected_existing_frames": selections}
    output["atlas_candidates"] = atlas
    output["limitations"] = [
        "No native integration or physical model compilation was performed in this audit.",
        "Full dense Step66 scoring, observation and controller streams remain on the user's machine; their SHA256 references and report counts are present, not their complete bytes.",
        "The complete returned canonical files permit exact rechecks of the original 100 Hz capsule-clearance audit; review telemetry remains a subset of dense native states.",
        "New configurations are measured relative to the sampled accepted schedules; the shared mannequin, controller, movement components and related source family do not constitute independent motions for evaluation splits.",
        "Paired-rate agreement is a measured comparison at corresponding nominal sample indices, not a convergence proof or a license to merge their clocks.",
        "These fixed-stance mannequin motions establish neither human biomechanics nor stepping, unrestricted choreography, perception accuracy or real-camera performance.",
    ]
    output["native_module_imported"] = "mujoco" in sys.modules
    output["elapsed_seconds"] = time.perf_counter() - started
    output["audit_script_sha256"] = digest(Path(__file__).read_bytes())
    output["status"] = "STEP66_RETURNED_MOTION_AUDIT_COMPLETE"
    publish("motion_audit.json", output)
    publish("atlas_frame_candidates.json", atlas)
    print(output["status"], flush=True)


if __name__ == "__main__":
    main()
