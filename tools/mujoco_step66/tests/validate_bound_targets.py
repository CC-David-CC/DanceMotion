#!/usr/bin/env python3
"""Evaluate Step66 desired targets with recovered, unchanged project code.

This analysis uses the expected-coordinate-layout fixture from Step50's
test_whole_body.context. It does not compile a native model, integrate motion,
manufacture a native mapping, or score an artificial motion recording.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dm66_reference as design


PARENT_REPORT_SHA256 = "70eb372f6cd85dd814775eee3bdd7b6f92827b76006a122414aeb5c38c155bd9"
PARENT_MODEL_SHA256 = "32405e083d0561837fa694e513b838fa6c2f25f2744bd23935e3bffaad5503ea"


class RefuseNativeImport:
    def find_spec(self, fullname, *args):
        if fullname == "mujoco" or fullname.startswith("mujoco."):
            raise AssertionError("This target-only check must not import MuJoCo")


def expected_layout_and_neutral(runtime):
    """Same coordinate fixture as the accepted Step50 pure reference tests."""
    mapping = {}
    a = d = 0
    for index, joint in enumerate(runtime.rig.order):
        kind = runtime.profile[joint]["type"]
        width = {"free": 7, "ball": 4, "hinge": 1, "fixed": 0}[kind]
        velocity_width = {"free": 6, "ball": 3, "hinge": 1, "fixed": 0}[kind]
        mapping[joint] = {
            "body_id": index + 1,
            "qpos_address": a if width else None,
            "qpos_width": width,
            "kind": kind,
        }
        a += width
        d += velocity_width
    initial = copy.deepcopy(runtime.clip["frames"][0]["people"][0])
    initial["id"] = "physics_dancer_001"
    initial["root_position"][:2] = [0.0, 0.0]
    initial["root_position"][2] += 0.001 - runtime.pp.proxy_minimum_z(
        runtime.geoms,
        *runtime.rig.forward(initial["local_rotations"], initial["root_position"]),
    )
    return mapping, a, d, initial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.output.is_relative_to(Path(__file__).resolve().parents[1]):
        parser.error("--output must be outside the package")
    root = args.project.resolve()
    if args.output.exists():
        raise FileExistsError("Analysis output already exists: " + str(args.output))
    start = time.perf_counter()
    sys.dont_write_bytecode = True
    sys.meta_path.insert(0, RefuseNativeImport())
    sys.path.insert(0, str(root / "tools/mujoco_step50"))
    import whole_checkpoint as wc

    # Run the actual low-level accepted-input checks; never substitute missing
    # receipts, traces, source files, or physical-profile data.
    runtime = wc.bind_runtime(root)
    snapshot = dict(runtime.snap)
    wc.snapshot_loaded(root, snapshot)
    report_path = root / "data/mujoco_step50/report.json"
    model_path = root / "data/mujoco_step50/actuated_model.xml"
    geometry_path = root / "data/mujoco_step50/target_geometry.json"
    policy_path = root / "data/mujoco_step37/collision_policy.json"
    for path in (report_path, model_path, geometry_path, policy_path):
        snapshot[str(path)] = path.read_bytes()
    wc.require(wc.digest(snapshot[str(report_path)]) == PARENT_REPORT_SHA256,
               "Parent Step50 report changed")
    wc.require(wc.digest(snapshot[str(model_path)]) == PARENT_MODEL_SHA256,
               "Parent Step50 model changed")
    prior = wc.strict(snapshot[str(report_path)])
    prior_geometry = wc.strict(snapshot[str(geometry_path)])
    policy = wc.strict(snapshot[str(policy_path)])
    mapping, nq, nv, neutral = expected_layout_and_neutral(runtime)
    refs = design.bind_all(runtime, mapping, nq, neutral, prior)
    audit = design.audit_bound_references(runtime, refs, prior)
    geometry = {}
    relative = {}
    for key, reference in refs.items():
        print("TARGET_GEOMETRY_BEGIN", key, flush=True)
        geometry[key] = runtime.jt.geometry(
            reference, runtime.geoms, runtime.upper, runtime.surface, policy,
        )
        relative[key] = runtime.tm.relative_probe(reference)
        print("TARGET_GEOMETRY_CHECKED", key,
              geometry[key]["minimum_enabled_capsule_gap_m"], flush=True)

    wc.require(geometry["regression_left"] == prior_geometry["whole_left"],
               "Regression sampled target geometry changed")
    baseline = next(row for row in prior["trials"] if row["label"] == "whole_left_1000hz")
    prior_probe = baseline["motion_metrics"]["relative_orientation"]["probe"]
    wc.require(all(probe == prior_probe for probe in relative.values()),
               "Accepted relative chest/pelvis target measurement changed")
    wc.unchanged(snapshot)
    wc.require("mujoco" not in sys.modules, "Unexpected native import")
    output = {
        "schema": "dancemotion.step66.target_analysis.v1",
        "status": "STEP66_DESIRED_TARGET_GEOMETRY_CHECKED",
        "scope": "Actual existing BoundTimeline, geometry and relative_probe functions; "
                 "100 Hz desired targets only; no native compilation, no integration, "
                 "no continuous-time clearance proof and no achieved-motion evidence.",
        "expected_coordinate_layout": {
            "fixture": "tools/mujoco_step50/test_whole_body.py:context",
            "nq": nq,
            "nv": nv,
            "mapping": mapping,
            "native_mapping": False,
            "body_id_values_are_fixture_ordinals": True,
        },
        "normal_low_level_input_binding_completed": True,
        "native_steps": 0,
        "native_module_imported": False,
        "parent_report_sha256": PARENT_REPORT_SHA256,
        "parent_model_sha256": PARENT_MODEL_SHA256,
        "design_source_sha256": wc.digest(Path(design.__file__).read_bytes()),
        "validator_sha256": wc.digest(Path(__file__).read_bytes()),
        "inputs_sha256": {
            Path(path).relative_to(root).as_posix(): wc.digest(raw)
            for path, raw in sorted(snapshot.items())
        },
        "inputs_unchanged": True,
        "reference_audit": audit,
        "target_geometry": geometry,
        "relative_orientation_probes": relative,
        "regression_target_geometry_exactly_matches_accepted_result": True,
        "all_relative_probe_descriptors_exactly_match_accepted_result": True,
        "elapsed_seconds": time.perf_counter() - start,
    }
    with args.output.open("x") as stream:
        json.dump(output, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(output["status"], str(args.output), flush=True)


if __name__ == "__main__":
    main()
