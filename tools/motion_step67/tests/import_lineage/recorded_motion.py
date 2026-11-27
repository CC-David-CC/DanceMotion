"""Import recorded canonical states without re-simulation, retargeting or floor repair.

One boundary converts the existing 100 Hz recording envelope into scene.v1.
All person fields and source timestamps are copied exactly; only integer frame
numbers are assigned. The fixed camera room comes from a hash-bound stage source.
This is recording fidelity, NOT a new motion/contact qualification.
"""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import io
import json
import math
import re
from pathlib import Path

from kinematics import make_dancer
from scene_contract import finite_vector, require_name, validate_scene

ROOT = Path(__file__).resolve().parents[1]
MODEL = "recorded_canonical.v1"
INSTANCE_MODEL = "recorded_instances.v1"
RECORDED_MODELS = frozenset((MODEL, INSTANCE_MODEL))
INSTANCE_REQUEST_SCHEMA = "dancemotion.recorded_instances_request.v1"
REPORT_SCHEMA = "dancemotion.bounded_moving_target_experiment.v1"
# These versioned experiment receipts share the SAME complete canonical trace
# envelope. Schema recognition does not change decoding, pose validation, or
# source reconstruction. Unknown receipt versions remain outside this boundary.
WHOLE_BODY_REPORT_SCHEMA = "dancemotion.support_aware_whole_body_experiment.v1"
PILOT_REPORT_SCHEMA = "dancemotion.step66.motion_qualification_pilot.v1"
REPORT_COMPLETION_STATUS = {
    REPORT_SCHEMA: "MOVING_TARGET_EXPERIMENT_COMPLETE",
    WHOLE_BODY_REPORT_SCHEMA: "MOVING_TARGET_EXPERIMENT_COMPLETE",
    PILOT_REPORT_SCHEMA: "MOTION_QUALIFICATION_PILOT_EXECUTION_COMPLETE",
}
REPORT_SCHEMAS = frozenset(REPORT_COMPLETION_STATUS)
# An ancestry edge is part of this receipt's declared contract. Shared model or
# controller inputs alone do not make every experiment a motion ancestor.
REPORT_PARENT_SCHEMA = {PILOT_REPORT_SCHEMA: WHOLE_BODY_REPORT_SCHEMA}
SOURCE_LINEAGE_SCHEMA = "dancemotion.recorded_source_lineage.v1"
SAMPLE_RATE_HZ = 100
CLOCK_TOLERANCE_S = 1e-8
MAX_RAW_BYTES = 64 * 1024 * 1024
MAX_SAMPLES = 100000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def strict_json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, f"Duplicate JSON key: {key}")
            result[key] = value
        return result
    def constant(value):
        raise ValueError(f"Nonfinite JSON constant: {value}")
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)


def evidence_path(root, relative):
    """Ordinary data files only; inspect symlinks before resolving them away."""
    require(isinstance(relative, str) and bool(relative), "Expected a project-relative data path")
    path = Path(relative)
    require(not path.is_absolute() and ".." not in path.parts and "\\" not in relative,
            "Evidence path must stay inside project/data")
    require(len(path.parts) >= 2 and path.parts[0] == "data", "Evidence must be under data/")
    root = Path(root).resolve()
    current = root
    for component in path.parts:
        current /= component
        require(not current.is_symlink(), f"Refusing symlink evidence: {current}")
    require(current.is_file(), f"Missing ordinary evidence file: {current}")
    return current


def read_evidence(root, relative, expected=None):
    path = evidence_path(root, relative)
    require(path.stat().st_size <= MAX_RAW_BYTES, f"Evidence file too large: {relative}")
    raw = path.read_bytes()
    digest = sha256(raw)
    if expected is not None:
        require(isinstance(expected, str) and re.fullmatch(r"[a-f0-9]{64}", expected) is not None,
                "Malformed expected SHA256")
        require(digest == expected, f"Evidence hash mismatch: {relative}")
    return raw, digest


def sibling_file(report_path, basename):
    require(isinstance(basename, str) and bool(basename) and basename not in (".", "..")
            and "/" not in basename and "\\" not in basename, "Expected an ordinary recording filename")
    return str(Path(report_path).parent / basename)


def read_recording(raw, trial):
    """Validate completeness; never normalize, clip, fill, resample or reorder."""
    count = trial.get("canonical_samples")
    require(type(count) is int and 2 <= count <= MAX_SAMPLES, "Invalid canonical sample count")
    with gzip.GzipFile(fileobj=io.BytesIO(raw), mode="rb") as stream:
        decoded = stream.read(MAX_RAW_BYTES + 1)
    require(len(decoded) <= MAX_RAW_BYTES, "Expanded recording exceeds input budget")
    lines = decoded.splitlines()
    require(len(lines) == count and all(line.strip() for line in lines), "Missing/extra/blank canonical samples")
    rows = [strict_json(line) for line in lines]
    joints = set(make_dancer().joints)
    pid = None
    clock_error = 0.0
    last_time = -math.inf
    for index, row in enumerate(rows):
        require(isinstance(row, dict) and set(row) == {"time_seconds", "person"},
                "Unexpected recording envelope; target fields must not masquerade as actual state")
        t = row["time_seconds"]
        require(type(t) in (int, float) and math.isfinite(t) and t > last_time,
                "Recording timestamps must be finite and strictly increasing")
        error = abs(t - index / SAMPLE_RATE_HZ)
        require(error <= CLOCK_TOLERANCE_S,
                "Recording is not complete on the supported 100 Hz clock; no automatic resampling")
        clock_error = max(clock_error, error)
        last_time = t
        p = row["person"]
        require(isinstance(p, dict) and set(p) == {"id", "root_position", "local_rotations"},
                "Unexpected person state fields")
        require_name(p["id"], "Recorded person ID")
        if pid is None:
            pid = p["id"]
        require(p["id"] == pid, "Recorded identity changed")
        finite_vector(p["root_position"], 3, "Recorded root")
        q = p["local_rotations"]
        require(isinstance(q, dict) and set(q) == joints, "Recording must contain all 32 canonical rotations")
        for name, value in q.items():
            finite_vector(value, 4, f"Recorded rotation {name}")
            require(abs(math.hypot(*value) - 1.0) < 1e-8,
                    f"Nonunit recorded rotation: {name}; refusing to silently normalize the source")
    duration = trial.get("duration_s")
    require(type(duration) in (int, float) and math.isfinite(duration)
            and abs(duration - rows[-1]["time_seconds"]) <= CLOCK_TOLERANCE_S,
            "Recording endpoint disagrees with trial duration")
    require(rows[-1]["person"] == trial.get("final_canonical_state"), "Final recorded state differs from report")
    require(rows[0]["person"]["root_position"][2] == trial.get("initial_pelvis_z_m"),
            "Initial recorded root differs from report")
    return rows, clock_error


def completed_report(report):
    """Recognize receipt completion without qualifying any physical behavior."""
    require(isinstance(report, dict), "Expected a canonical-recording experiment report")
    schema = report.get("schema")
    require(isinstance(schema, str), "Expected a supported experiment report schema")
    status = REPORT_COMPLETION_STATUS.get(schema)
    require(status is not None and report.get("status") == status,
            "Expected a completed supported canonical-recording experiment report")


def sha256_value(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def source_lineage_tokens(recordings):
    """Read source identity and bound ancestry through one catalog boundary.

Descriptors come from this module's evidence decoder and are preserved by native
capture. This helper checks their lineage structure; it does not independently
authenticate arbitrary caller-created metadata or assign a training/test split.
Historical descriptors have no ancestry object and retain exactly their prior
canonical-recording and source-experiment tokens.
"""
    require(isinstance(recordings, dict) and bool(recordings), "Missing recording inventory")
    tokens = set()
    for recording in recordings.values():
        require(isinstance(recording, dict), "Invalid recording descriptor")
        canonical, experiment = recording.get("canonical_sha256"), recording.get("source_report_sha256")
        require(sha256_value(canonical) and sha256_value(experiment), "Malformed recording identity hash")
        tokens.update(("recording:" + canonical, "experiment:" + experiment))
        if "source_lineage" not in recording:
            continue
        lineage = recording["source_lineage"]
        require(isinstance(lineage, dict)
                and set(lineage) == {"schema", "ancestor_reports", "split_assignment"}
                and lineage["schema"] == SOURCE_LINEAGE_SCHEMA,
                "Unsupported source lineage descriptor")
        require(lineage["split_assignment"] == "unassigned", "Unsupported source lineage split assignment")
        ancestors = lineage["ancestor_reports"]
        require(isinstance(ancestors, list) and bool(ancestors), "Empty source ancestry")
        seen_hashes, seen_paths = {experiment}, set()
        if isinstance(recording.get("source_report"), str):
            seen_paths.add(Path(recording["source_report"]).as_posix())
        for ancestor in ancestors:
            require(isinstance(ancestor, dict)
                    and set(ancestor) == {"source_report", "source_report_sha256"},
                    "Malformed ancestor report reference")
            relative, expected = ancestor["source_report"], ancestor["source_report_sha256"]
            require(isinstance(relative, str) and relative and "\\" not in relative,
                    "Invalid ancestor report path")
            path = Path(relative)
            require(not path.is_absolute() and ".." not in path.parts
                    and len(path.parts) >= 2 and path.parts[0] == "data",
                    "Ancestor report must stay inside project/data")
            require(sha256_value(expected), "Malformed ancestor report hash")
            require(expected not in seen_hashes and path.as_posix() not in seen_paths,
                    "Repeated or cyclic source ancestry")
            seen_hashes.add(expected); seen_paths.add(path.as_posix())
            tokens.add("experiment:" + expected)
    return sorted(tokens)


def verified_source_lineage(root, report_relative, report_sha, report,
                            model_sha, definitions, stage_relative, stage_sha):
    """Bind explicit parent-report edges without inventing a lineage grouping.

Supported legacy reports are leaves. The pilot declares its whole-body parent
by hash both in its report and plan; the hash must resolve to exactly one input
path and to actual completed parent bytes with the same model/body/stage. This
validates source identity, never the parent's or child's motion score.
"""
    current = report
    seen_hashes, seen_paths = {report_sha}, {Path(report_relative).as_posix()}
    ancestors, inputs = [], {}
    while True:
        expected_parent_schema = REPORT_PARENT_SCHEMA.get(current["schema"])
        plan = current.get("plan")
        if expected_parent_schema is None:
            require("parent_report_sha256" not in current
                    and not (isinstance(plan, dict) and "parent_report_sha256" in plan),
                    "Receipt schema does not declare a parent-report contract")
            break
        parent_sha = current.get("parent_report_sha256")
        require(sha256_value(parent_sha) and isinstance(plan, dict)
                and plan.get("parent_report_sha256") == parent_sha,
                "Parent report identity is missing or differs from the declared plan")
        require(current.get("split_assignment") == plan.get("split_assignment") == "unassigned",
                "Parented source must retain its unassigned split")
        bound = current.get("input_sha256")
        require(isinstance(bound, dict), "Parented source lacks input bindings")
        paths = [relative for relative, value in bound.items() if value == parent_sha]
        require(len(paths) == 1, "Parent report must resolve to exactly one bound input path")
        parent_relative = paths[0]
        require(isinstance(parent_relative, str), "Invalid bound parent path")
        require(parent_sha not in seen_hashes and Path(parent_relative).as_posix() not in seen_paths,
                "Repeated or cyclic source ancestry")
        raw, actual_sha = read_evidence(root, parent_relative, parent_sha)
        parent = strict_json(raw)
        completed_report(parent)
        require(parent["schema"] == expected_parent_schema, "Unsupported parent report schema")
        require(parent.get("model_sha256") == model_sha, "Parent and recording mechanical models differ")
        parent_model = sibling_file(parent_relative, parent.get("model_file"))
        read_evidence(root, parent_model, model_sha)
        parent_inputs = parent.get("input_sha256")
        require(isinstance(parent_inputs, dict)
                and all(parent_inputs.get(relative) == expected for relative, expected in definitions.items()),
                "Parent and recording canonical body definitions differ")
        require(parent_inputs.get(stage_relative) == stage_sha, "Parent and recording stage sources differ")
        for relative, expected in ((parent_relative, actual_sha), (parent_model, model_sha)):
            require(relative not in inputs or inputs[relative] == expected, "Conflicting ancestor source binding")
            inputs[relative] = expected
        ancestors.append({"source_report": parent_relative, "source_report_sha256": actual_sha})
        seen_hashes.add(actual_sha); seen_paths.add(Path(parent_relative).as_posix())
        current = parent
    if not ancestors:
        return None, {}
    return {"schema": SOURCE_LINEAGE_SCHEMA, "ancestor_reports": ancestors,
            "split_assignment": "unassigned"}, inputs


def load_recorded_trial(root, report_relative, trial_label, stage_relative):
    """One evidence decoder for individual recordings and scene instances."""
    from box_stage import validate_stage
    report_raw, report_sha = read_evidence(root, report_relative)
    report = strict_json(report_raw)
    completed_report(report)
    require_name(trial_label, "Trial")
    candidates = [t for t in report.get("trials", []) if t.get("label") == trial_label]
    require(len(candidates) == 1, "Trial absent or duplicated")
    trial = candidates[0]
    # This gate establishes a complete supported recording, not a passing motion.
    require(trial.get("completed") is True, "This importer requires a complete trial; partial recordings are retained separately")
    canonical_relative = sibling_file(report_relative, trial.get("canonical_file"))
    require(canonical_relative.endswith("_canonical.jsonl.gz"), "Expected a canonical, not dense/target, recording")
    canonical_raw, canonical_sha = read_evidence(root, canonical_relative, trial.get("canonical_sha256"))
    model_relative = sibling_file(report_relative, report.get("model_file"))
    _, model_sha = read_evidence(root, model_relative, report.get("model_sha256"))
    expected_stage = report.get("input_sha256", {}).get(stage_relative)
    require(expected_stage is not None, "Stage source is not bound by the experiment report")
    stage_raw, stage_sha = read_evidence(root, stage_relative, expected_stage)
    original = strict_json(stage_raw)
    stage = copy.deepcopy(validate_stage(original.get("stage")))
    # Binding the historical FK/surface definitions prevents importing with a
    # different body while retaining the same state numbers and claiming parity.
    definitions = {}
    for name in ("kinematics.py", "body_geometry.py", "surface_geometry.py", "shoe_geometry.py"):
        relative = f"src/{name}"
        expected = report.get("input_sha256", {}).get(relative)
        require(isinstance(expected, str), f"Report lacks canonical body definition: {relative}")
        path = Path(root) / relative
        require(not (Path(root)/"src").is_symlink() and not path.is_symlink() and path.is_file(),
                f"Missing ordinary body definition: {relative}")
        require(sha256(path.read_bytes()) == expected, f"Canonical body changed since recording: {relative}")
        definitions[relative] = expected
    lineage, lineage_inputs = verified_source_lineage(
        root, report_relative, report_sha, report, model_sha, definitions, stage_relative, stage_sha)
    rows, clock_error = read_recording(canonical_raw, trial)
    motion = {"model": MODEL, "trial": trial_label,
              "source_report": report_relative, "source_report_sha256": report_sha,
              "canonical_file": canonical_relative, "canonical_sha256": canonical_sha,
              "physics_model_file": model_relative, "physics_model_sha256": model_sha,
              "stage_source": stage_relative, "stage_source_sha256": stage_sha,
              "source_sample_rate_hz": SAMPLE_RATE_HZ,
              "recorded_samples": len(rows),
              "clock_roundoff_tolerance_s": CLOCK_TOLERANCE_S,
              "canonical_definition_sha256": definitions}
    receipt = {"status": "RECORDED_MOTION_SOURCE_VERIFIED", "trial": trial_label,
               "person_id": rows[0]["person"]["id"], "samples": len(rows),
               "sample_rate_hz": SAMPLE_RATE_HZ,
               "first_recorded_time_s": rows[0]["time_seconds"],
               "last_recorded_time_s": rows[-1]["time_seconds"],
               "sample_span_s": (len(rows)-1)/SAMPLE_RATE_HZ,
               "maximum_clock_roundoff_s": clock_error,
               "stored_timestamps_preserved": True, "person_states_exactly_preserved": True,
               "source_trial_completed": trial["completed"],
               "source_motion_verdict": copy.deepcopy(trial.get("motion_verdict")),
               "input_sha256": {report_relative: report_sha, canonical_relative: canonical_sha,
                                model_relative: model_sha, stage_relative: stage_sha, **definitions},
               "simulation_steps_performed": 0, "retargeting_or_floor_repair": False,
               "limitations": ["Recording fidelity, not a new physics or controller qualification",
                   "100 Hz saved canonical states, not every 1000/2000 Hz integration state",
                   "Rigid collision soles and rendered deforming shoes are different surface models",
                   "Original world positions and all rotations retained; no stage-slot relocation",
                   "Frame 1..N spans (N-1)/100 seconds; an encoded N-frame video would include an extra frame interval",
                   "No training labels, image sequence, forces or sub-sample truth produced"]}
    if lineage is not None:
        motion["source_lineage"] = copy.deepcopy(lineage)
        receipt["source_lineage"] = copy.deepcopy(lineage)
        for relative, expected in lineage_inputs.items():
            require(relative not in receipt["input_sha256"] or receipt["input_sha256"][relative] == expected,
                    "Conflicting source ancestry binding")
            receipt["input_sha256"][relative] = expected
        source_lineage_tokens({"recording": motion})
    return rows, stage, motion, receipt


def compile_import(root, report_relative, trial_label, stage_relative):
    """Historical singleton serialization; uses the common recording decoder."""
    rows, stage, motion, receipt = load_recorded_trial(root, report_relative, trial_label, stage_relative)
    frames = [{"frame": i + 1, "time_seconds": row["time_seconds"],
               "people": [copy.deepcopy(row["person"]) ]} for i, row in enumerate(rows)]
    clip = {"schema": "dancemotion.scene.v1", "fps": SAMPLE_RATE_HZ,
            "stage": stage, "motion": motion, "frames": frames}
    validate_scene(clip)
    return clip, receipt


def validate_instance_request(request):
    """One through ten immutable scene identities; explicit horizontal placement.

    No automatic numbering, placement, phase, cropping, actor synthesis or
    nearest-time matching. List order only controls serialization/display order.
    """
    require(isinstance(request, dict) and set(request) == {"schema", "stage_source", "instances"},
            "Unexpected instance request fields")
    require(request["schema"] == INSTANCE_REQUEST_SCHEMA, "Unknown instance request schema")
    require(isinstance(request["stage_source"], str), "Missing stage source")
    entries = request["instances"]
    require(isinstance(entries, list) and 1 <= len(entries) <= 10, "Use 1 through 10 instances")
    ids = set()
    for entry in entries:
        require(isinstance(entry, dict) and set(entry) == {"id", "report", "trial", "translation_xy_m"},
                "Unexpected instance fields; rotation, vertical shift, scale and retiming are unsupported")
        pid = require_name(entry["id"], "Scene identity")
        require(pid not in ids, "Duplicate scene identity: " + pid); ids.add(pid)
        require_name(entry["trial"], "Source trial")
        require(isinstance(entry["report"], str), "Missing source report")
        finite_vector(entry["translation_xy_m"], 2, "Instance horizontal translation")
    return copy.deepcopy(request)


def request_from_motion(motion):
    """Decode the versioned composition descriptor, not the expanded scene poses."""
    require(isinstance(motion, dict) and motion.get("model") == INSTANCE_MODEL, "Not an instance recording")
    records = motion.get("recordings")
    require(isinstance(records, dict) and records, "Missing recording inventory")
    entries = []
    for inst in motion.get("instances", []):
        require(isinstance(inst, dict) and inst.get("recording_id") in records, "Unknown instance recording")
        source = records[inst["recording_id"]]
        entries.append({"id":inst.get("id"), "report":source.get("source_report"),
                        "trial":source.get("trial"), "translation_xy_m":inst.get("translation_xy_m")})
    return validate_instance_request({"schema":INSTANCE_REQUEST_SCHEMA,
                                     "stage_source":motion.get("stage_source"), "instances":entries})


def place_person(person, instance):
    """The only placement operation. Retain all rotations and the original Z."""
    result = copy.deepcopy(person)
    result["id"] = instance["id"]
    for axis in (0, 1):
        delta = instance["translation_xy_m"][axis]
        if delta != 0:
            result["root_position"][axis] = person["root_position"][axis] + delta
    return result


def compile_instances(root, request):
    """Expand a list of recording instances into the ordinary shared scene model.

    Source timestamps must match EXACTLY, not just nominally. Thus every actor in
    a rendered sample refers to the same stored source time. Different clocks,
    partial clips, phase offsets and time interpolation require a future contract.
    Recording bytes and local rotations are never changed.
    """
    request = validate_instance_request(request)
    loaded = {}; recordings = {}; instances = []; inputs = {}; stage = clock = None
    source_receipts = {}; max_error = 0.0
    for entry in request["instances"]:
        key = (entry["report"], entry["trial"])
        if key not in loaded:
            rows, candidate_stage, descriptor, receipt = load_recorded_trial(
                root, key[0], key[1], request["stage_source"])
            times = [r["time_seconds"] for r in rows]
            if stage is None: stage, clock = candidate_stage, times
            require(candidate_stage == stage, "Recording stage differs")
            require(times == clock, "Recordings do not share the exact stored sample clock; no retiming")
            rid = "recording_" + sha256(json.dumps({"report":key[0], "trial":key[1],
                "canonical_sha256":descriptor["canonical_sha256"]}, sort_keys=True).encode())
            loaded[key] = (rid, rows)
            recordings[rid] = descriptor
            source_receipts[rid] = receipt
            for relative, digest in receipt["input_sha256"].items():
                require(relative not in inputs or inputs[relative] == digest, "Conflicting source binding")
                inputs[relative] = digest
            max_error = max(max_error, receipt["maximum_clock_roundoff_s"])
        rid, rows = loaded[key]
        instances.append({"id":entry["id"], "recording_id":rid,
                          "source_person_id":rows[0]["person"]["id"],
                          "translation_xy_m":copy.deepcopy(entry["translation_xy_m"])})
    by_recording = {rid:rows for rid,rows in loaded.values()}
    frames = [{"frame":i+1, "time_seconds":t,
               "people":[place_person(by_recording[v["recording_id"]][i]["person"],v)
                         for v in instances]} for i,t in enumerate(clock)]
    motion = {"model":INSTANCE_MODEL, "stage_source":request["stage_source"],
              "stage_source_sha256":inputs[request["stage_source"]],
              "recordings":recordings, "instances":instances,
              "source_sample_rate_hz":SAMPLE_RATE_HZ, "recorded_samples":len(clock),
              "clock_policy":"exact_common_stored_timestamps; no_retiming",
              "placement":"constant_world_XY_translation; original_Z_and_rotations",
              "interaction":"independent_recording_composition; no_coupled_dynamics"}
    clip = {"schema":"dancemotion.scene.v1", "fps":SAMPLE_RATE_HZ,
            "stage":copy.deepcopy(stage), "motion":motion, "frames":frames}
    validate_scene(clip)
    receipt = {"status":"RECORDED_INSTANCES_SOURCE_VERIFIED",
               "person_ids":[v["id"] for v in instances], "person_count":len(instances),
               "unique_recording_count":len(recordings), "samples":len(clock),
               "person_states_checked":len(clock)*len(instances),
               "sample_rate_hz":SAMPLE_RATE_HZ, "sample_span_s":(len(clock)-1)/SAMPLE_RATE_HZ,
               "first_recorded_time_s":clock[0], "last_recorded_time_s":clock[-1],
               "maximum_clock_roundoff_s":max_error,
               "stored_timestamps_preserved":True, "local_rotations_exactly_preserved":True,
               "root_z_exactly_preserved":True, "declared_placement_only":True,
               "instances":copy.deepcopy(instances), "source_recordings":source_receipts,
               "input_sha256":inputs, "simulation_steps_performed":0,
               "retargeting_or_floor_repair":False, "coupled_dynamics":False,
               "limitations":["Independent recorded bodies with declared constant horizontal placements; no interacting physics.",
                   "Scene identity is separate from source identity; reused recordings are not new independent performances.",
                   "100 Hz saved source states, not continuous-time collision certification.",
                   "Room, separation and fixed-camera framing require the shared geometry audit.",
                   "Inherited human-anatomy, contact and impact-model limitations remain.",
                   "Visibility, learned association and tracking are not inferred from source IDs."]}
    return clip, receipt


def annotation_provenance(clip):
    """One read-only source registry for the image-label export boundary."""
    motion = clip.get("motion", {})
    if motion.get("model") != INSTANCE_MODEL:
        return None  # Historical singleton capture artifacts keep their schema.
    return {"schema":"dancemotion.recording_instances_provenance.v1",
            "recordings":copy.deepcopy(motion["recordings"]),
            "instances":copy.deepcopy(motion["instances"]),
            "clock_policy":motion["clock_policy"], "placement":motion["placement"],
            "interaction":motion["interaction"]}


def validate_recorded_clip(clip, root=None):
    """Reconstruct from hash-bound ACTUAL samples and require exact fidelity."""
    root = ROOT if root is None else Path(root)
    motion = clip.get("motion")
    require(isinstance(motion, dict) and motion.get("model") in RECORDED_MODELS,
            "Missing recorded-motion provenance")
    if motion["model"] == INSTANCE_MODEL:
        expected, receipt = compile_instances(root, request_from_motion(motion))
    else:
        expected, receipt = compile_import(root, motion.get("source_report"), motion.get("trial"),
                                           motion.get("stage_source"))
    require(clip == expected, "Scene differs from its recorded evidence or declared placement; no undeclared edits, retiming or camera refits")
    return receipt


def recheck_inputs(root, receipt):
    for relative, expected in receipt["input_sha256"].items():
        if relative.startswith("data/"):
            read_evidence(root, relative, expected)
        else:
            path = Path(root) / relative
            require(not path.is_symlink() and path.is_file() and sha256(path.read_bytes()) == expected,
                    f"Input changed during operation: {relative}")


def main():
    from box_stage import measure_geometry, output_path, publish_json
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--instances", help="Project-relative recording instance request JSON")
    p.add_argument("--report", default="data/mujoco_step38/report.json")
    p.add_argument("--trial", default="arm_motion_1000hz")
    p.add_argument("--stage-source", default="data/phrase_step33.json")
    p.add_argument("--output-name", default="physics_step39")
    args = p.parse_args()
    name = require_name(args.output_name, "Output name")
    source_path = output_path(Path("data") / f"{name}.json")
    report_path = output_path(Path("data") / f"{name}_import_report.json")
    require(not source_path.exists() and not report_path.exists(), "Output exists; choose a fresh output name")
    if args.instances:
        raw, request_digest = read_evidence(ROOT, args.instances)
        clip, receipt = compile_instances(ROOT, strict_json(raw))
        receipt["instance_request"] = args.instances
        receipt["instance_request_sha256"] = request_digest
    else:
        clip, receipt = compile_import(ROOT, args.report, args.trial, args.stage_source)
    receipt["geometry_measurements"] = measure_geometry(clip)
    recheck_inputs(ROOT, receipt)
    publish_json(source_path, clip)
    # Re-read the actual serialized scene, not an unpersisted Python object.
    written = strict_json(source_path.read_bytes())
    validate_recorded_clip(written, ROOT)
    receipt["scene_file"] = str(source_path.relative_to(ROOT))
    receipt["scene_sha256"] = sha256(source_path.read_bytes())
    recheck_inputs(ROOT, receipt)
    receipt["inputs_unchanged"] = True
    publish_json(report_path, receipt)
    print(receipt["status"], flush=True)
    print(f"People: {receipt.get('person_count', 1)} | Samples: {len(clip['frames'])} | Timeline: 100 Hz | Sample span: {receipt['sample_span_s']:g} s")
    print("Minimum rendered-surface clearance (preserved, m):", receipt["geometry_measurements"]["minimum_active_surface_clearance_m"])
    print("Recording-to-frame clock roundoff (s):", receipt["maximum_clock_roundoff_s"])
    print("Source:", source_path)
    print("Report:", report_path)
    print("No simulation, smoothing, target substitution or floor correction. Any XY placement is declared.")


if __name__ == "__main__":
    main()
