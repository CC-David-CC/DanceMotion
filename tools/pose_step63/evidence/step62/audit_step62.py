#!/usr/bin/env python3
"""Read-only audit of returned DanceMotion Step 62 evidence.

Checks returned bytes and numerical/record consistency. This is not a Blender
execution, a new ray-intersection algorithm, or evidence of learned inference.
Optional dependency roots supply earlier, hash-identified project files.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import itertools
import json
import math
from pathlib import Path
import re

from PIL import Image


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def inverse4(matrix):
    a = [list(map(float, row)) + [float(i == j) for j in range(4)]
         for i, row in enumerate(matrix)]
    for col in range(4):
        pivot = max(range(col, 4), key=lambda i: abs(a[i][col]))
        if abs(a[pivot][col]) < 1e-15:
            raise ValueError("Singular camera matrix")
        a[col], a[pivot] = a[pivot], a[col]
        scale = a[col][col]
        a[col] = [x / scale for x in a[col]]
        for row in range(4):
            if row != col:
                scale = a[row][col]
                a[row] = [x - scale * y for x, y in zip(a[row], a[col])]
    return [row[4:] for row in a]


def camera_from_signature(signature):
    # Every returned camera is this explicitly supported optics profile.
    assert signature["type"] == "PERSP"
    assert signature["sensor_fit"] == "HORIZONTAL"
    assert signature["shift"] == [0.0, 0.0]
    w, h = signature["resolution"]
    f = signature["lens"] * w / signature["sensor_width"]
    camera = inverse4(signature["matrix_world"])
    camera[1] = [-x for x in camera[1]]
    camera[2] = [-x for x in camera[2]]
    return [[f, 0., w / 2], [0., f, h / 2], [0., 0., 1.]], camera


def project(world, k, transform):
    q = [sum(a * b for a, b in zip(row, list(world) + [1.]))
         for row in transform[:3]]
    assert q[2] > 0
    v = [sum(a * b for a, b in zip(row, q)) for row in k]
    return [v[0] / v[2], v[1] / v[2]], q[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--return-dir", type=Path, required=True)
    parser.add_argument("--dependency-root", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.return_dir.resolve()
    roots = [root] + [p.resolve() for p in args.dependency_root]
    checks = []
    missing = set()

    def check(name, condition, details=None):
        checks.append({"check": name, "passed": bool(condition), "details": details})

    def load(path):
        return json.loads((root / path).read_text())

    def resolve(path):
        for base in roots:
            candidate = (base / path).resolve()
            if candidate.is_relative_to(base) and candidate.is_file():
                return candidate
        missing.add(path)
        return None

    manifest = load("return_manifest.json")
    expected = dict(manifest["prior_files_referenced_not_duplicated"])
    expected.update(manifest["files"])
    actual = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}
    check("archive manifest covers exactly the 27 non-manifest files",
          actual == set(manifest["files"]) | {"return_manifest.json"})
    included_hashes = []
    for path, sha in manifest["files"].items():
        included_hashes.append({"path": path, "sha256": digest(root / path), "expected": sha})
    check("all included manifest SHA-256 values match",
          all(r["sha256"] == r["expected"] for r in included_hashes), len(included_hashes))

    prior_available = []
    for path, sha in manifest["prior_files_referenced_not_duplicated"].items():
        available = resolve(path)
        if available:
            prior_available.append({"path": path, "sha256": digest(available), "expected": sha})
    check("available prior dependencies match their exact hashes",
          all(r["sha256"] == r["expected"] for r in prior_available), len(prior_available))

    annotations = load("data/capture_step62_smoke/annotations.json")
    report = load("data/framing_step62/report.json")
    measurements = load("data/framing_step62/measurements.json")
    observations = load("data/framing_step62/observations.json")
    supervision = load("data/framing_step62/supervision.json")
    registry = load("data/framing_step62/artifacts.json")["items"]
    trace = load("data/framing_step62/reader_trace.json")
    baseline_path = resolve("data/capture_step52_sequence/annotations.json")
    baseline = json.loads(baseline_path.read_text()) if baseline_path else None
    html = (root / "renders/framing_step62/index.html").read_text()
    review = json.loads(re.search(r'<script id="DATA" type="application/json">(.*?)</script>', html, re.S).group(1))
    for path, sha in report["output_sha256"].items():
        check("reported output hash: " + path, digest(root / path) == sha == expected[path])
    check("registry paths and hashes agree with manifest",
          all(expected.get(v["path"]) == v["sha256"] for v in registry.values()), len(registry))
    input_hashes_not_in_return_manifest = {path: sha for path, sha in annotations["input_sha256"].items() if path not in expected}
    check("native capture input hashes represented in manifest agree",
          all(expected[path] == sha for path, sha in annotations["input_sha256"].items() if path in expected))
    check("complete 32-joint naming is unique", len(set(annotations["joint_names"])) == 32)
    names = set(annotations["joint_names"])
    frames = [701, 737, 749, 797]
    relations = ["full", "partial", "outside", "full"]
    check("four required source samples retained",
          annotations["selected_source_frames"] == frames == [f["frame"] for f in review["frames"]])
    check("reported framing equals measurements",
          report["framing"] == measurements["framing"])
    check("full / partial / outside / full measured relation sequence",
          [r["domain"]["relation"] for r in measurements["framing"]] == relations)
    check("no physics or native-scene save reported",
          annotations["simulation_steps_performed"] == 0 and not annotations["native_scene_saved"]
          and report["physics_steps"] == 0 and not report["native_scene_saved"])
    if baseline is not None:
        check("accepted recording-instance provenance retained exactly",
              annotations["recording_instances"] == baseline["recording_instances"])
        check("accepted render settings retained exactly", annotations["render_settings"] == baseline["render_settings"])

    catalog = {o["id"]: o for o in observations["items"]}
    allowed_observation_keys = {"id", "image_asset_id", "stream_id", "timestamp_s", "width", "height"}
    check("20 learner-facing image observations retain only sensor/routing fields",
          len(catalog) == 20 and all(set(v) == allowed_observation_keys for v in catalog.values()))
    check("20 supervision bindings correspond exactly to catalog",
          set(catalog) == set(supervision["bindings"]))
    check("four world samples retained", len(supervision["world_samples"]) == 4)

    image_audits = []
    per_frame = []
    native_max = 0.0
    projection_max = 0.0
    new_joint_checks = 0
    all_projection_checks = 0
    off_image_new = 0
    fixed_image_paths = []
    subsets = 0
    exposure_attribution_checks = 0
    fixed_source_comparisons = 0
    surface_counts = Counter()
    joint_counts = Counter()
    for image_rec, frame_rec, html_frame, measure, packet in zip(
            annotations["images"], annotations["frames"], review["frames"],
            measurements["framing"], trace["packets"]):
        frame = frame_rec["source_frame"]
        prefix = f"frame {frame}: "
        people = {p["id"]: p for p in frame_rec["people"]}
        check(prefix + "complete two-person truth agrees with review",
              set(people) == {"dancer_001", "dancer_002"}
              and all(set(p["joints_world_m"]) == names for p in people.values())
              and frame_rec["people"] == html_frame["complete_people"])
        check(prefix + "same exact timestamp everywhere",
              len({frame_rec["time_seconds"], image_rec["time_seconds"], html_frame["time_seconds"],
                   measure["time_seconds"], packet["timestamp_s"]}) == 1)
        check(prefix + "review preserves measured domain", html_frame["domain"] == measure["domain"])
        check(prefix + "complete world reference agrees",
              html_frame["world_sample_id"] == packet["world_sample_id"]
              and supervision["world_samples"][html_frame["world_sample_id"]]["source_frame"] == frame)
        native = image_rec["native_witness"]
        check(prefix + "returned native before/after witnesses agree",
              native["scene_snapshot_before"] == native["scene_snapshot_after"]
              and native["original_snapshot_before"] == native["original_snapshot_after"]
              and native["materials_before"] == native["materials_after"])
        if baseline is not None:
            original_frame = next(f for f in baseline["frames"] if f["source_frame"] == frame)
            original_images = [i for i in baseline["images"] if i["source_frame"] == frame]
            check(prefix + "complete recorded state unchanged from accepted Step52 sequence",
                  original_frame == frame_rec)
            check(prefix + "native scene fingerprint matches all four original fixed captures",
                  len(original_images) == 4 and
                  all(i["native_witness"]["scene_snapshot_before"] == i["native_witness"]["scene_snapshot_after"]
                      == native["original_snapshot_before"]["sha256"] for i in original_images))
        evidence = load(f"data/framing_step62/evidence_{frame:06}.json")
        ev_id, ev = next(iter(evidence["views"].items()))
        check(prefix + "64 joint queries retained",
              len(ev["joint_queries"]) == 64 and
              {(j["person_id"], j["joint"]) for j in ev["joint_queries"]}
              == {(pid, j) for pid in people for j in names})
        check(prefix + "828 persistent material samples retained",
              set(ev["surface_samples"]) == set(review["samples"]) and len(ev["surface_samples"]) == 828)
        check(prefix + "evidence binds exact world sample and observation",
              evidence["world_sample_id"] == html_frame["world_sample_id"]
              and ev["observation_id"] == packet["framing_observation_id"]
              and supervision["bindings"][ev["observation_id"]]["view_id"] == ev_id)
        evidence_lookup = {(j["person_id"], j["joint"]): j for j in ev["joint_queries"]}
        annotation_lookup = {(p["id"], j): q for p in image_rec["people"] for j, q in p["joints"].items()}
        check(prefix + "query positions and projections match complete truth and capture",
              all(j["joint_world_m"] == people[pid]["joints_world_m"][name]
                  and j["original_projection"] == annotation_lookup[(pid, name)]
                  for (pid, name), j in evidence_lookup.items()))
        for j in ev["joint_queries"]:
            joint_counts[j["surface"]["classification"]] += 1

        new_view = next(v for v in html_frame["views"] if v["camera_id"] == review["new_camera"])
        check(prefix + "new camera review preserves raw evidence",
              new_view["surface_samples"] == ev["surface_samples"]
              and new_view["people"] == image_rec["people"])
        check(prefix + "five current images include new camera even when looking away",
              len(html_frame["views"]) == 5 and len(set(v["camera_id"] for v in html_frame["views"])) == 5
              and set(packet["new_observation_ids"]) == {v["observation_id"] for v in html_frame["views"]}
              and packet["current_view_count"] == 5)

        frame_surface = Counter(r["state"] for r in ev["surface_samples"].values())
        surface_counts.update(frame_surface)
        outside_joints = 0
        frame_projection_max = 0.0
        for view in html_frame["views"]:
            obs = catalog[view["observation_id"]]
            asset = registry[obs["image_asset_id"]]
            path = (root / "renders/framing_step62" / view["image"]).resolve()
            canonical_path = str(path.relative_to(root))
            check(prefix + view["camera_id"] + " image provenance",
                  asset["path"] == canonical_path and asset["sha256"] == expected[canonical_path]
                  and obs["stream_id"] == view["stream_id"] and obs["timestamp_s"] == html_frame["time_seconds"])
            available = resolve(canonical_path)
            if available:
                with Image.open(available) as im:
                    im.verify()
                with Image.open(available) as im:
                    im.load()
                    valid_image = im.size == (view["width"], view["height"]) and im.mode == "RGB"
                check(prefix + view["camera_id"] + " PNG fully decodes", valid_image)
                image_audits.append({"source_frame": frame, "camera_id": view["camera_id"],
                                     "path": canonical_path, "sha256": digest(available),
                                     "size": [view["width"], view["height"]]})
            if view["camera_id"] == review["new_camera"]:
                signature = native["camera_signature"]
                check(prefix + "new PNG size/hash matches capture",
                      (root / canonical_path).stat().st_size == image_rec["file"]["bytes"]
                      and digest(root / canonical_path) == image_rec["file"]["sha256"])
            else:
                fixed_image_paths.append(canonical_path)
                signature = native["original_snapshot_before"]["cameras"][view["camera_id"]]
            k, transform = camera_from_signature(signature)
            check(prefix + view["camera_id"] + " all 64 projected labels retained",
                  {p["id"] for p in view["people"]} == set(people)
                  and all(set(p["joints"]) == names for p in view["people"]))
            for person in view["people"]:
                for name, projection in person["joints"].items():
                    xy, depth = project(people[person["id"]]["joints_world_m"][name], k, transform)
                    delta = max(abs(x - y) for x, y in zip(xy, projection["pixel_xy"]))
                    projection_max = max(projection_max, delta)
                    frame_projection_max = max(frame_projection_max, delta)
                    all_projection_checks += 1
                    assert abs(depth - projection["camera_depth_m"]) < 1e-8
                    assert projection["within_clip"] == (signature["clip"][0] <= depth <= signature["clip"][1])
                    assert projection["in_image"] == (0 <= xy[0] < view["width"] and 0 <= xy[1] < view["height"])
                    if view["camera_id"] == review["new_camera"]:
                        native_xy = native["projected_joint_pixels"][person["id"]][name]
                        # The production verifier reports Euclidean pixel distance.
                        native_max = max(native_max, math.dist(xy, native_xy))
                        new_joint_checks += 1
                        outside_joints += not projection["in_image"]
            for sid, sample in view["surface_samples"].items():
                assert sample["state"] in {"exposed_sample", "occluded_same_dancer", "occluded_same_part",
                                             "occluded_other_dancer", "occluded_environment", "boundary_unresolved",
                                             "outside_camera_domain"}
                if sample["state"] == "outside_camera_domain":
                    assert sample["hit"] is None and sample["target_distance_m"] is None
                    assert sample["domain_status"] in {"outside_image", "outside_clip"}
                    assert not (sample["projection"]["in_image"] and sample["projection"]["within_clip"])
                if sample["state"] == "exposed_sample":
                    assert sample["projection"]["in_image"] and sample["projection"]["within_clip"]
                    assert sample["hit"]["owner_id"] == review["samples"][sid]["owner_id"]
                    assert abs(sample["hit"]["distance_before_target_m"]) <= 1e-7
            if view["camera_id"] != review["new_camera"]:
                binding = supervision["bindings"][view["observation_id"]]
                ref = supervision["views"][binding["view_id"]]["projected_labels_ref"]
                source = resolve(registry[ref["asset_id"]]["path"])
                if source:
                    source_data = json.loads(source.read_text())
                    for part in ref["pointer"].strip("/").split("/"):
                        source_data = source_data[int(part)] if isinstance(source_data, list) else source_data[part]
                    check(prefix + view["camera_id"] + " prior projected labels unchanged", source_data == view["people"])
                    fixed_source_comparisons += 1
        off_image_new += outside_joints
        check(prefix + "all 320 projections reproduce from returned native camera matrices",
              frame_projection_max <= 0.002, frame_projection_max)

        sample_ids = set(review["samples"])
        exposures = {v["camera_id"]: {sid for sid, r in v["surface_samples"].items()
                                     if r["state"] == "exposed_sample"} for v in html_frame["views"]}
        for count in range(6):
            for selected in itertools.combinations(review["camera_order"], count):
                union = set().union(*(exposures[camera] for camera in selected))
                attributed = {sid: sorted(camera for camera in selected if sid in exposures[camera])
                              for sid in sample_ids}
                assert {sid for sid, cameras in attributed.items() if cameras} == union
                assert not selected or all(camera in selected for cameras in attributed.values() for camera in cameras)
                subsets += 1
                exposure_attribution_checks += len(attributed)
        all_exposed = set().union(*exposures.values())
        check(prefix + "reader exposure counts reproduce from named camera evidence",
              packet["framing_view_exposed_samples"] == len(exposures[review["new_camera"]])
              and packet["all_view_exposed_samples"] == len(all_exposed)
              and packet["empty_selection_exposed_samples"] == 0)
        if frame == 749:
            check(prefix + "valid looking-away image retains all labels outside the camera domain",
                  outside_joints == 64 and frame_surface == Counter({"outside_camera_domain": 828})
                  and all(j["surface"]["classification"] == "outside_camera_domain" for j in ev["joint_queries"]))
            check(prefix + "reported empty-body frustum has zero actor intersections",
                  not measure["domain"]["body_geometry_in_view"]
                  and all(a["intersecting_triangles"] == 0 for a in measure["domain"]["actors"].values()))
        per_frame.append({"source_frame": frame, "recorded_time_seconds": frame_rec["time_seconds"],
                          "framing_relation": measure["domain"]["relation"],
                          "new_camera_off_image_joint_count": outside_joints,
                          "new_camera_surface_states": dict(sorted(frame_surface.items())),
                          "new_camera_exposed_samples": len(exposures[review["new_camera"]]),
                          "all_five_cameras_exposed_samples": len(all_exposed),
                          "maximum_recomputed_projection_error_px": frame_projection_max})

    check("all 256 new projections agree with returned Blender witness under 0.002 px", native_max <= 0.002, native_max)
    check("reported native max reproduced", abs(native_max - report["capture_verification"]["maximum_native_projection_error_px"]) < 1e-9)
    check("16 fixed observations reuse unique prior paths", len(fixed_image_paths) == len(set(fixed_image_paths)) == 16)
    check("new camera retains finite unbounded off-image coordinates", off_image_new > 64 and projection_max <= 0.002)
    check("all declared four-state counts agree",
          report["counts"]["new_joint_queries"] == new_joint_checks == 256
          and report["counts"]["new_surface_queries"] == sum(surface_counts.values()) == 3312
          and report["counts"]["joint_projection_records"] == all_projection_checks == 1280)

    result = {
        "schema": "dancemotion.step62.return_audit.v1",
        "status": "RETURNED_EVIDENCE_CHECKS_PASSED" if all(c["passed"] for c in checks) else "RETURNED_EVIDENCE_CHECK_FAILED",
        "scope": "Returned bytes, native-witness recomputation, cross-record consistency and selected-camera evidence. No Blender or independent ray extraction executed.",
        "check_count": len(checks), "failed_checks": [c for c in checks if not c["passed"]],
        "included_files_hashed": len(included_hashes), "prior_files_hashed": len(prior_available),
        "png_images_decoded": len(image_audits), "all_view_joint_projections_recomputed": all_projection_checks,
        "new_camera_native_witness_comparisons": new_joint_checks,
        "maximum_projection_error_from_returned_native_matrices_px": projection_max,
        "maximum_new_camera_native_witness_error_px": native_max,
        "unclamped_new_camera_off_image_labels": off_image_new,
        "new_surface_state_counts": dict(sorted(surface_counts.items())),
        "new_joint_query_class_counts": dict(sorted(joint_counts.items())),
        "camera_subsets_including_empty": subsets,
        "sample_attribution_checks": exposure_attribution_checks,
        "fixed_source_label_comparisons": fixed_source_comparisons,
        "per_frame": per_frame,
        "fixed_image_paths": fixed_image_paths,
        "missing_prior_paths": sorted(missing),
        "capture_input_hashes_not_in_return_manifest": input_hashes_not_in_return_manifest,
        "limits": [
            "Native Blender capture success and user visual approval predate this audit.",
            "Geometry/frustum and ray claims remain reported native/prior evidence unless underlying meshes and source algorithms are separately checked.",
            "The 16 reused fixed PNGs and earlier source files can only be rehashed/decoded if a supplied dependency root contains them.",
            "Returned hash consistency does not independently authenticate an untrusted renderer or reconstruct historical native files.",
            "No learned pose completion, tracking, camera estimation or fusion is evaluated."
        ],
        "checks": checks, "included_hashes": included_hashes, "prior_hashes": prior_available,
        "images": image_audits,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ["status", "check_count", "failed_checks", "included_files_hashed",
                                           "prior_files_hashed", "png_images_decoded", "all_view_joint_projections_recomputed",
                                           "maximum_projection_error_from_returned_native_matrices_px",
                                           "maximum_new_camera_native_witness_error_px", "unclamped_new_camera_off_image_labels",
                                           "camera_subsets_including_empty"]}, indent=2))
    return 0 if not result["failed_checks"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
