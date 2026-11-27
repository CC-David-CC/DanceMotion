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
REPORT_SCHEMA = "dancemotion.bounded_moving_target_experiment.v1"
# These versioned experiment receipts share the SAME complete canonical trace
# envelope. Schema recognition does not change decoding, pose validation, or
# source reconstruction. Unknown receipt versions remain outside this boundary.
REPORT_SCHEMAS = frozenset((
    REPORT_SCHEMA,
    "dancemotion.support_aware_whole_body_experiment.v1",
))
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


def compile_import(root, report_relative, trial_label, stage_relative):
    """Read the evidence once and construct one ordinary canonical scene."""
    from box_stage import validate_stage
    report_raw, report_sha = read_evidence(root, report_relative)
    report = strict_json(report_raw)
    require(isinstance(report, dict) and report.get("schema") in REPORT_SCHEMAS
            and report.get("status") == "MOVING_TARGET_EXPERIMENT_COMPLETE",
            "Expected a completed supported canonical-recording experiment report")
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
    rows, clock_error = read_recording(canonical_raw, trial)
    frames = [{"frame": i + 1, "time_seconds": row["time_seconds"],
               "people": [copy.deepcopy(row["person"]) ]} for i, row in enumerate(rows)]
    motion = {"model": MODEL, "trial": trial_label,
              "source_report": report_relative, "source_report_sha256": report_sha,
              "canonical_file": canonical_relative, "canonical_sha256": canonical_sha,
              "physics_model_file": model_relative, "physics_model_sha256": model_sha,
              "stage_source": stage_relative, "stage_source_sha256": stage_sha,
              "source_sample_rate_hz": SAMPLE_RATE_HZ,
              "recorded_samples": len(rows),
              "clock_roundoff_tolerance_s": CLOCK_TOLERANCE_S,
              "canonical_definition_sha256": definitions}
    clip = {"schema": "dancemotion.scene.v1", "fps": SAMPLE_RATE_HZ,
            "stage": stage, "motion": motion, "frames": frames}
    validate_scene(clip)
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
    return clip, receipt


def validate_recorded_clip(clip, root=None):
    """Reconstruct from hash-bound ACTUAL samples and require exact fidelity."""
    root = ROOT if root is None else Path(root)
    motion = clip.get("motion")
    require(isinstance(motion, dict) and motion.get("model") == MODEL, "Missing recorded-motion provenance")
    expected, receipt = compile_import(root, motion.get("source_report"), motion.get("trial"),
                                       motion.get("stage_source"))
    require(clip == expected, "Scene differs from its recorded evidence; no root offsets, pose edits, clock changes or camera refits")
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
    p.add_argument("--report", default="data/mujoco_step38/report.json")
    p.add_argument("--trial", default="arm_motion_1000hz")
    p.add_argument("--stage-source", default="data/phrase_step33.json")
    p.add_argument("--output-name", default="physics_step39")
    args = p.parse_args()
    name = require_name(args.output_name, "Output name")
    source_path = output_path(Path("data") / f"{name}.json")
    report_path = output_path(Path("data") / f"{name}_import_report.json")
    require(not source_path.exists() and not report_path.exists(), "Output exists; choose a fresh output name")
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
    print("RECORDED_MOTION_SOURCE_VERIFIED", flush=True)
    print(f"Trial: {args.trial} | Samples: {len(clip['frames'])} | Timeline: 100 Hz | Sample span: {receipt['sample_span_s']:g} s")
    print("Minimum rendered-surface clearance (preserved, m):", receipt["geometry_measurements"]["minimum_active_surface_clearance_m"])
    print("Recording-to-frame clock roundoff (s):", receipt["maximum_clock_roundoff_s"])
    print("Source:", source_path)
    print("Report:", report_path)
    print("No simulation, smoothing, target substitution, root adjustment or floor correction.")


if __name__ == "__main__":
    main()
