#!/usr/bin/env python3
"""Bounded Step64 pure integration check on an explicitly constructed fixture.

Compiles real accepted recordings and derives three-actor geometry from saved
Step59 snapshots. The PNG bytes are borrowed fixture bytes, not renders of the
derived scene. This script never calls Blender or emits a native-success claim.
Only the newly created output directory is written.
"""
from __future__ import annotations
import argparse
import copy
import gzip
import hashlib
import importlib
import itertools
import json
from pathlib import Path
import shutil
import sys
import time


FRAMES = (701, 749, 797)
PATHS = {"source": "data/physics_step64.json",
         "annotation": "data/capture_step64_smoke/annotations.json",
         "plan": "data/attribution_step64/surface_plan.json",
         "measurements": "data/attribution_step64/measurements.json"}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def write(root, relative, value):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = value if isinstance(value, bytes) else (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    with path.open("xb") as f:
        f.write(raw)
    return digest(raw)


def load(path):
    return json.loads(path.read_text())


def module_bindings(reference, package):
    dirs = [package, reference / "src", reference / "tools/capture_step40",
            reference / "tools/observations_step55", reference / "tools/occlusion_step54",
            reference / "tools/occlusion_step59"]
    sys.path[:0] = [str(p.resolve()) for p in dirs]
    names = ["recorded_motion", "capture_core", "capture_schedule", "kinematics", "surface_geometry",
             "inspection_scene", "stage_scene", "mesh_rays", "dm54_geometry", "dm59_measure",
             "dm55_adapter", "dm55_io", "dm55_catalog", "dm59_supervision"]
    modules = {name: importlib.import_module(name) for name in names}
    modules.update(core=modules["capture_core"], geometry=modules["dm54_geometry"], measure=modules["dm59_measure"])
    return modules, importlib.import_module("dm64_catalog")


def cloned_snapshot(original, source_entry, third_entry):
    assert source_entry["report"] == third_entry["report"] and source_entry["trial"] == third_entry["trial"]
    result = copy.deepcopy(original)
    old_prefix, new_prefix = source_entry["id"] + ".", third_entry["id"] + "."
    dx = third_entry["translation_xy_m"][0] - source_entry["translation_xy_m"][0]
    dy = third_entry["translation_xy_m"][1] - source_entry["translation_xy_m"][1]
    added = []
    for row in original["objects"]:
        old_name = row["metadata"]["name"]
        if not old_name.startswith(old_prefix):
            continue
        new_name = new_prefix + old_name[len(old_prefix):]
        new = copy.deepcopy(row)
        new["metadata"]["name"] = new_name
        new["metadata"]["matrix_world"][0][3] += dx
        new["metadata"]["matrix_world"][1][3] += dy
        result["registry"][new_name] = {**result["registry"][old_name], "owner_id": third_entry["id"]}
        added.append(new)
    assert len(added) == 69
    result["objects"].extend(added)
    result["objects"].sort(key=lambda r: r["metadata"]["name"])
    result["registry"] = dict(sorted(result["registry"].items()))
    return result


def must_reject(action, label):
    try:
        action()
    except (ValueError, KeyError):
        return label
    raise AssertionError("Expected contract rejection: " + label)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference-project", required=True, type=Path)
    p.add_argument("--package", required=True, type=Path)
    p.add_argument("--prior-root", required=True, type=Path)
    p.add_argument("--request", required=True, type=Path)
    p.add_argument("--preplan-report", required=True, type=Path)
    p.add_argument("--output-project", required=True, type=Path)
    args = p.parse_args()
    started = time.monotonic()
    root = args.output_project.resolve()
    root.mkdir(parents=True, exist_ok=False)
    sys.dont_write_bytecode = True
    modules, catalog_module = module_bindings(args.reference_project.resolve(), args.package.resolve())
    rm, core = modules["recorded_motion"], modules["capture_core"]
    request = load(args.request)
    preplan = load(args.preplan_report)
    clip, receipt = rm.compile_instances(args.reference_project, request)
    assert receipt["person_count"] == 3 and receipt["unique_recording_count"] == 2 and len(clip["frames"]) == 1401
    source_hash = write(root, PATHS["source"], clip)
    write(root, "CONSTRUCTED_OFFLINE_FIXTURE.json", {
        "status": "CONSTRUCTED_OFFLINE_FIXTURE", "new_rgb_renders": 0, "native_execution": False,
        "geometry": "Copied Step59 geometry plus renamed/translated dancer_001 meshes for dancer_003.",
        "pixels": "Borrowed old PNG bytes are only valid-RGB catalog fixtures and do not depict the derived three-actor scene.",
        "source_request_sha256": digest(args.request.read_bytes()),
        "source_performances": 2, "scene_instances": 3})
    base = load(args.prior_root / "data/capture_step52_sequence/annotations.json")
    selected = [clip["frames"][frame - 1] for frame in FRAMES]
    schedule = modules["capture_schedule"].build_schedule(selected, 100, None, camera_order=list(core.CAMERAS))
    bundle = {"clip": clip, "selected": selected,
              "source_relative": PATHS["source"], "report_relative": "CONSTRUCTED_OFFLINE_FIXTURE.json",
              "blend_relative": "NO_NATIVE_BLEND_WAS_CREATED", "capture_schedule": schedule,
              "schedule_file": None, "input_sha256": {PATHS["source"]: source_hash},
              "report": {"fixed_cameras": {c: base["cameras"][c]["native_signature"] for c in core.CAMERAS}}}
    annotations = core.dataset_header(bundle, "capture_step64_smoke")
    annotations["status"] = "CONSTRUCTED_OFFLINE_FIXTURE"
    annotations["limitations"] = ["Pure test fixture: borrowed pixels do not depict derived geometry; no native execution."]
    annotations["render_settings"] = base["render_settings"]
    for truth in annotations["frames"]:
        for cid in annotations["camera_order"]:
            old = next(im for im in base["images"] if im["source_frame"] == truth["source_frame"] and im["camera_id"] == cid)
            rel = f"renders/capture_step64_smoke/{cid}_{truth['source_frame']:06d}.png"
            raw = (args.prior_root / old["path"]).read_bytes()
            h = write(root, rel, raw)
            annotations["images"].append({"source_frame": truth["source_frame"], "time_seconds": truth["time_seconds"],
                "camera_id": cid, "path": rel, "file": {**old["file"], "sha256": h},
                "people": core.expected_image_people(truth, annotations["cameras"][cid])})
    write(root, PATHS["annotation"], annotations)
    identities = catalog_module.identity_rows(clip, annotations, modules)['frames']
    assert len(identities) == 3
    geometry, measure = modules["dm54_geometry"], modules["dm59_measure"]
    first_entry, third_entry = request["instances"][0], request["instances"][2]
    plan = None
    records, summaries = [], []
    sample_total = joint_total = 0
    for frame in identities:
        number = frame["truth"]["source_frame"]
        saved = args.prior_root / f"data/occlusion_step59/meshes_{number:06d}.json.gz"
        raw = saved.read_bytes()
        assert digest(raw) in set(preplan["source_hashes"].values())
        evidence = cloned_snapshot(json.loads(gzip.decompress(raw)), first_entry, third_entry)
        geo = geometry.world_geometry(evidence, evidence["registry"])
        if plan is None:
            plan = measure.surface_plan(evidence, evidence["registry"])
            assert len(plan["samples"]) == 1242
            write(root, PATHS["plan"], plan)
        print(f"STEP64_CONSTRUCTED_MEASURE frame={number} cameras=4 samples_per_camera=1242", flush=True)
        record = measure.measure_frame(frame, frame["views"], evidence, plan, modules)
        rel = f"data/attribution_step64/evidence_{number:06d}.json"
        h = write(root, rel, record)
        mesh_rel = f"data/attribution_step64/meshes_{number:06d}.json.gz"
        mesh_hash = write(root, mesh_rel, gzip.compress((json.dumps(evidence, sort_keys=True, separators=(",", ":")) + "\n").encode(), mtime=0))
        summaries.append({"source_frame": number, "evidence_file": rel, "evidence_sha256": h,
                          "mesh_file": mesh_rel, "mesh_sha256": mesh_hash})
        records.append(record)
        for view in record["views"].values():
            sample_total += len(view["surface_samples"])
            joint_total += len(view["joint_queries"])
        del geo, evidence
    assert sample_total == 14904 and joint_total == 1152
    summary = {"schema": "dancemotion.step64.measurements.v1", "status": "CONSTRUCTED_OFFLINE_FIXTURE",
               "samples": summaries, "source_frames": list(FRAMES), "native_execution": False,
               "joint_queries": joint_total, "surface_queries": sample_total}
    write(root, PATHS["measurements"], summary)
    catalog, store, supervisor = catalog_module.build_catalog(root, clip, annotations, modules, summary, PATHS)
    before = copy.deepcopy(catalog.observations)
    sample_ids = set(plan["samples"])
    assert len(catalog.by_id) == 12 and len(catalog.stream_ids) == 4 and len(catalog.supervision["world_samples"]) == 3
    assert all(set(row) == modules["dm55_catalog"].OBS_FIELDS for row in catalog.observations["items"])
    groups_checked = orderings_checked = 0
    for record in records:
        by_oid = {view["observation_id"]: view for view in record["views"].values()}
        for count in range(5):
            for subset in itertools.combinations(sorted(by_oid), count):
                expected = {sid: sorted(oid for oid in subset if by_oid[oid]["surface_samples"][sid]["state"] == "exposed_sample") for sid in sample_ids}
                for order in itertools.permutations(subset):
                    coverage = supervisor.coverage(order, world_sample_id=record["world_sample_id"])
                    assert coverage["sample_witnesses"] == expected
                    assert coverage["complete_target_retained"] is True and coverage["learned_fusion"] is False
                    assert set(coverage["unsupported_sample_ids"]) == {sid for sid, witnesses in expected.items() if not witnesses}
                    orderings_checked += 1
                group_inputs = catalog.inputs(store, subset)
                assert len(group_inputs) == len(subset)
                if not subset:
                    assert group_inputs == () and all(not ids for ids in expected.values())
                else:
                    target = supervisor.target(subset[0])
                    assert len(target["complete_pose"]) == 3 and sum(len(p["joints_world_m"]) for p in target["complete_pose"]) == 96
                    assert {p["id"] for p in target["complete_pose"]} == {"dancer_001", "dancer_002", "dancer_003"}
                    target["complete_pose"][0]["id"] = "mutation_probe"
                    assert supervisor.target(subset[0])["complete_pose"][0]["id"] != "mutation_probe"
                groups_checked += 1
        by_camera = {view["camera_id"]: view for view in record["views"].values()}
        for sid in preplan["common_two_blocker_witnesses"]:
            assert plan["samples"][sid]["owner_id"] == "dancer_003"
            for cid, blocker in [("room_NE", "dancer_002"), ("room_SE", "dancer_001")]:
                value = by_camera[cid]["surface_samples"][sid]
                assert value["state"] == "occluded_other_dancer" and value["hit"]["owner_id"] == blocker
            assert any(by_camera[c]["surface_samples"][sid]["state"] == "exposed_sample" for c in ["room_NW", "room_SW"])
    assert catalog.observations == before
    all_ids = list(catalog.by_id)
    worlds = list(catalog.supervision["world_samples"])
    first = next(iter(records[0]["views"].values()))["observation_id"]
    later = next(v["observation_id"] for v in records[1]["views"].values() if v["camera_id"] != next(iter(records[0]["views"].values()))["camera_id"])
    rejected = []
    rejected.append(must_reject(lambda: supervisor.coverage([first, first]), "duplicate observation"))
    rejected.append(must_reject(lambda: supervisor.coverage([first, later]), "mixed source timestamps"))
    wrong_world = next(w for w in worlds if w != records[0]["world_sample_id"])
    rejected.append(must_reject(lambda: supervisor.coverage([first], world_sample_id=wrong_world), "mismatched explicit world"))
    rejected.append(must_reject(lambda: supervisor.coverage([]), "empty input without explicit supervisor world"))
    bad = copy.deepcopy(catalog.observations)
    bad["items"][0]["joint_world_m"] = [0, 0, 0]
    rejected.append(must_reject(lambda: modules["dm55_catalog"].Catalog(bad, catalog.supervision, catalog.assets), "truth field in image observation"))
    splits = {oid: "train" for oid in all_ids}
    splits[all_ids[-1]] = "test"
    rejected.append(must_reject(lambda: modules["dm55_catalog"].validate_splits(catalog, splits), "same lineage across train/test"))
    assert modules["dm55_adapter"].world_identity(clip) != modules["dm55_adapter"].world_identity(load(args.reference_project / "data/physics_step52.json"))
    store.recheck_all()
    result = {"schema": "dancemotion.step64.constructed_integration.v1", "status": "CONSTRUCTED_OFFLINE_INTEGRATION_PASSED",
              "native_execution": False, "new_rgb_renders": 0, "borrowed_png_fixture_files": 12,
              "scene_instances": 3, "distinct_source_recordings": 2, "timestamped_world_joint_targets": 288,
              "joint_projection_and_ray_records": joint_total, "persistent_material_samples": len(plan["samples"]),
              "material_view_queries": sample_total, "camera_subsets_including_empty": groups_checked,
              "ordered_selections_including_empty": orderings_checked,
              "frozen_preplan_two_blocker_witnesses_preserved": len(preplan["common_two_blocker_witnesses"]),
              "rejected_contract_violations": rejected, "observations_mutated": False,
              "elapsed_seconds": time.monotonic() - started,
              "limits": ["Derived geometry and borrowed pixels are test fixtures, not a native capture or fresh extraction.",
                         "Uses the inherited geometry/ray/coverage implementation; this is integration verification, not an independent ray algorithm.",
                         "Native actor meshes, opaque materials, pixel appearance, and fixed witness outcomes still require the requested local Blender run."]}
    write(root, "constructed_test_result.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
