#!/usr/bin/env python3
"""Review returned Step63 bytes against the accepted source recordings.

Read-only outside the output JSON. Runs no Blender and changes no experiment.
Requires the surviving hash-bound project source/recording files and Pillow.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
from html.parser import HTMLParser
import json
import math
from pathlib import Path
import sys
from urllib.parse import unquote, urlsplit
import zipfile

from PIL import Image


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def inverse4(matrix):
    a = [list(map(float, row)) + [float(i == j) for j in range(4)] for i, row in enumerate(matrix)]
    for c in range(4):
        p = max(range(c, 4), key=lambda i: abs(a[i][c]))
        assert abs(a[p][c]) > 1e-15
        a[c], a[p] = a[p], a[c]
        s = a[c][c]
        a[c] = [x / s for x in a[c]]
        for r in range(4):
            if r != c:
                s = a[r][c]
                a[r] = [x - s * y for x, y in zip(a[r], a[c])]
    return [row[4:] for row in a]


def camera(signature):
    assert signature["type"] == "PERSP" and signature["sensor_fit"] == "HORIZONTAL"
    assert signature["shift"] == [0.0, 0.0]
    w, h = signature["resolution"]
    f = signature["lens"] * w / signature["sensor_width"]
    transform = inverse4(signature["matrix_world"])
    transform[1] = [-x for x in transform[1]]
    transform[2] = [-x for x in transform[2]]
    return [[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], transform


def project(point, k, transform):
    q = [sum(a * b for a, b in zip(row, list(point) + [1.0])) for row in transform[:3]]
    assert q[2] > 0
    v = [sum(a * b for a, b in zip(row, q)) for row in k]
    return [v[0] / v[2], v[1] / v[2]], q[2]


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attributes):
        for key, value in attributes:
            if key in {"href", "src"} and value:
                self.links.append(value)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--return-dir", type=Path, required=True)
    p.add_argument("--reference-project", type=Path, required=True)
    p.add_argument("--prior-root", type=Path, action="append", default=[])
    p.add_argument("--delivered-package", type=Path, required=True)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    root, reference = args.return_dir.resolve(), args.reference_project.resolve()
    package = root / "tools/pose_step63"
    roots = [root, reference] + [path.resolve() for path in args.prior_root]
    checks = []

    def check(name, result, details=None):
        checks.append({"name": name, "passed": bool(result), "details": details})

    def resolve(relative):
        for base in roots:
            path = (base / relative).resolve()
            if path.is_relative_to(base) and path.is_file():
                return path
        return None

    manifest = read(root / "return_manifest.json")
    with zipfile.ZipFile(args.archive) as archive:
        check("archive CRC and exact declared inventory", archive.testzip() is None
              and set(archive.namelist()) == set(manifest["files"]) | {"return_manifest.json"}
              and len(archive.namelist()) == len(set(archive.namelist())))
    payload_hashes = {path: sha(root / path) for path in manifest["files"]}
    check("all 96 returned payload hashes match", payload_hashes == manifest["files"] and len(payload_hashes) == 96)
    package_manifest = read(package / "SHA256SUMS.json")
    check("installed package exactly matches original delivered package",
          all((package / path).read_bytes() == (args.delivered_package / path).read_bytes()
              for path in list(package_manifest) + ["SHA256SUMS.json"]))
    check("installed package content hashes match", all(sha(package / path) == value for path, value in package_manifest.items()))
    checkpoint = read(package / "checkpoint.json")
    report = read(root / "data/pose_step63/report.json")
    plan = read(root / "data/pose_step63/plan.json")
    check("checkpoint hashes agree across installed source, plan, report, return manifest",
          checkpoint["files"] == plan["checkpoint_sha256"] == report["checkpoint_sha256"]
          == manifest["prior_files_referenced_not_duplicated"])
    known, missing = {}, {}
    for path, value in checkpoint["files"].items():
        actual = resolve(path)
        if actual:
            known[path] = sha(actual)
        else:
            missing[path] = value
    check("all available accepted checkpoint bytes agree",
          all(value == checkpoint["files"][path] for path, value in known.items()), len(known))
    check("success report and exact bounded counts",
          report["status"] == "SINGLE_DANCER_POSE_ATLAS_VERIFIED"
          and report["images"] == plan["expected_images"] == 48
          and report["unique_timestamped_joint_targets"] == plan["expected_unique_timestamped_joint_targets"] == 384
          and report["joint_projection_checks"] == plan["expected_image_joint_projection_checks"] == 1536)
    check("unmodified source/capture and lineage declarations",
          report["runtime_sources_replaced"] == [] and report["new_source_performances"] == 0
          and report["parent_experiments"] == 1 and report["split_assignment"] == "unassigned"
          and report["simulation_steps"] == 0 and report["learned_inference"] is False)
    check("all eight completed command logs are bound to successful executions",
          len(report["commands"]) == 8 and all(c["returncode"] == 0 and sha(root / c["log"]) == c["log_sha256"]
                                              for c in report["commands"]))

    # Only import source files whose archived checkpoint identity was checked.
    for name in ["src/recorded_motion.py", "src/kinematics.py", "src/inspection_scene.py",
                 "src/surface_geometry.py", "tools/capture_step40/capture_core.py",
                 "tools/capture_step40/capture_schedule.py"]:
        assert sha(reference / name) == checkpoint["files"][name]
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(package), str(reference / "src"), str(reference / "tools/capture_step40")]
    import recorded_motion as rm
    import capture_core as core
    import capture_schedule as schedule
    from dm63_selection import select_pose_atlas
    from dm63_review import review_html
    from kinematics import make_dancer
    from box_stage import project as ideal_project

    base = read(reference / checkpoint["base_source"])
    base_inspection = read(reference / checkpoint["base_inspection"])
    accepted_capture = read(reference / "data/capture_step52_smoke/annotations.json")
    rm.validate_recorded_clip(base, reference)
    rig = make_dancer()
    cases = []
    captures = {}
    source_states = 0
    world_target_count = projection_count = png_count = 0
    maximum_projection_difference = maximum_world_difference = 0.0
    maximum_native_difference = maximum_ideal_difference = 0.0
    all_input_bindings_missing = set()
    captured_image_paths = set()

    for declaration, case_report in zip(plan["cases"], report["cases"]):
        name, pid = declaration["name"], declaration["person_id"]
        paths = declaration["paths"]
        prefix = name + ": "
        clip = read(root / paths["source"])
        request = read(root / paths["request"])
        expected_clip, receipt = rm.compile_instances(reference, request)
        check(prefix + "full singleton recording reconstructs exactly", clip == expected_clip)
        check(prefix + "instance schema and source performance retain exact identity",
              clip["motion"]["model"] == rm.INSTANCE_MODEL and request == declaration["instances_request"]
              and len(request["instances"]) == 1 and request["instances"][0]["id"] == pid
              and request["instances"][0]["trial"] == declaration["trial"])
        check(prefix + "original stage and full source clock preserved",
              clip["stage"] == base["stage"] and clip["fps"] == 100 and len(clip["frames"]) == 1401)
        feature_samples = []
        original_states_match = True
        for frame, original in zip(clip["frames"], base["frames"]):
            original_person = next(person for person in original["people"] if person["id"] == pid)
            original_states_match &= frame["frame"] == original["frame"] and frame["time_seconds"] == original["time_seconds"] and frame["people"] == [original_person]
            person = frame["people"][0]
            positions, _ = rig.forward(person["local_rotations"], person["root_position"])
            center = positions["pelvis"]
            feature_samples.append({"source_frame": frame["frame"], "time_seconds": frame["time_seconds"],
                                    "joints_root_relative_m": {j: [point[a] - center[a] for a in range(3)] for j, point in positions.items()}})
            source_states += 1
        check(prefix + "all 1401 actor states and timestamps equal accepted two-dancer source", original_states_match)
        selected = select_pose_atlas(feature_samples, count=6)
        stored_coverage = read(root / paths["coverage"])
        check(prefix + "complete selection and coverage reproduce exactly from all source samples",
              selected == stored_coverage == declaration["atlas"] and selected["coverage"] == case_report["coverage"])
        check(prefix + "six original selected frames retained",
              selected["selected_source_frames"] == declaration["selected_source_frames"] == [1, 402, 551, 649, 743, 877])
        print("STEP63_RETURN_SOURCE_AND_SELECTION_VERIFIED " + name + " states=1401", flush=True)

        imported = read(root / paths["import"])
        native = read(root / paths["inspection"])
        check(prefix + "import receipt binds exact verified recording",
              all(imported.get(k) == v for k, v in receipt.items())
              and imported["scene_file"] == paths["source"] and imported["scene_sha256"] == sha(root / paths["source"])
              and imported["instance_request"] == paths["request"] and imported["instance_request_sha256"] == sha(root / paths["request"]))
        check(prefix + "native readback receipt binds exact source and singleton provenance",
              native["status"] == "INSPECTION_SCENE_VERIFIED" and native["recorded_motion"] == receipt
              and native["verified_after_native_file_reopen"] is True and native["native_file_unchanged_during_readback"] is True
              and native["source_manifest"] == paths["source"] and native["source_sha256"] == sha(root / paths["source"])
              and native["blend_file"] == paths["blend"] and native["person_count"] == 1
              and native["source_samples"] == native["person_states_checked"] == 1401)
        check(prefix + "native camera profile unchanged", native["blender_version"] == "5.0.1"
              and native["fixed_cameras"] == base_inspection["fixed_cameras"] and native["fixed_camera_count"] == 4
              and native["sample_geometry_tolerance_m"] == 1e-6)
        core.check_geometry_audit(native["geometry_audit"], 1401)
        check(prefix + "native geometry report retains original count and tolerance", True)
        room = native["box_stage"]["native_checks"]
        check(prefix + "native full-recording projection report retains original count and tolerance",
              room["status"] == "BOX_STAGE_NATIVE_VERIFIED" and room["perspective_projection_checks"] == 1401 * 32 * 4
              and room["projection_tolerance_px"] == .002 and room["maximum_projection_error_px"] <= .002)

        ann_path = "data/" + paths["capture"] + "/annotations.json"
        ann = read(root / ann_path)
        captures[name] = ann
        cap_report = read(root / ("data/" + paths["capture"] + "/report.json"))
        check(prefix + "capture reports agree with aggregate report",
              all(cap_report.get(k) == v for k, v in case_report["capture"].items())
              and cap_report["annotations_sha256"] == sha(root / ann_path))
        check(prefix + "capture binds exact source, native receipt, schedule and scene hash",
              ann["source_manifest"] == paths["source"] and ann["inspection_report"] == paths["inspection"]
              and ann["blend_file"] == paths["blend"]
              and ann["input_sha256"][paths["source"]] == sha(root / paths["source"])
              and ann["input_sha256"][paths["inspection"]] == sha(root / paths["inspection"])
              and ann["input_sha256"][paths["blend"]] == native["blend_sha256"])
        for path, h in ann["input_sha256"].items():
            existing = resolve(path)
            if existing:
                check(prefix + "input bytes: " + path, sha(existing) == h)
            else:
                all_input_bindings_missing.add(path)
                if path in checkpoint["files"]:
                    check(prefix + "unavailable source hash remains checkpoint-bound: " + path, checkpoint["files"][path] == h)
        runtime_hashes = []
        for filename, h in ann["implementation_sha256"].items():
            rel = "tools/capture_step40/" + filename
            existing = resolve(rel)
            if existing:
                runtime_hashes.append(sha(existing) == h)
            elif rel in checkpoint["files"]:
                runtime_hashes.append(checkpoint["files"][rel] == h)
            else:
                all_input_bindings_missing.add(rel)
        check(prefix + "available capture implementation identities unchanged", all(runtime_hashes), len(runtime_hashes))
        work = read(root / paths["schedule"])
        schedule.validate_request(work)
        chosen_frames = [clip["frames"][frame - 1] for frame in declaration["selected_source_frames"]]
        expected_schedule = schedule.build_schedule(chosen_frames, 100, None, camera_order=plan["camera_order"])
        check(prefix + "capture schedule retains exact sparse original clock",
              ann["capture_schedule"] == cap_report["capture_schedule"] == expected_schedule
              and work["source_sha256"] == sha(root / paths["source"]) and work["presentation_fps"] is None)
        check(prefix + "no camera mode or render-settings change",
              "camera_samples" not in ann and "camera_request" not in ann
              and ann["render_settings"] == accepted_capture["render_settings"]
              and ann["simulation_steps_performed"] == 0 and ann["animation_rebuilt"] is False
              and ann["native_scene_saved"] is False and ann["recording_instances"] == rm.annotation_provenance(clip))
        check(prefix + "all fixed camera native signatures retained",
              set(ann["cameras"]) == set(plan["camera_order"])
              and all(v["native_signature"] == native["fixed_cameras"][cam] for cam, v in ann["cameras"].items()))
        check(prefix + "all 32 canonical joint names retained", set(ann["joint_names"]) == set(rig.order) and len(ann["joint_names"]) == 32)

        world_by_frame = {}
        for source, target in zip(chosen_frames, ann["frames"]):
            fresh = core.frame_truth(source, 100, rm.annotation_provenance(clip))
            check(prefix + "exact selected ground truth at frame " + str(source["frame"]), fresh == target)
            world_by_frame[source["frame"]] = target["people"][0]
            world_target_count += len(target["people"][0]["joints_world_m"])

        local_max_native = local_max_projected = local_max_ideal = 0.0
        snapshot_by_frame = {}
        minimum_margin = 1.0
        for image in ann["images"]:
            path = root / image["path"]
            with Image.open(path) as im:
                im.verify()
            with Image.open(path) as im:
                im.load()
                assert im.mode == "RGB" and list(im.size) == [image["file"]["width"], image["file"]["height"]] == [1280, 720]
            assert sha(path) == image["file"]["sha256"] == manifest["files"][image["path"]]
            assert path.stat().st_size == image["file"]["bytes"]
            captured_image_paths.add(image["path"])
            png_count += 1
            frame, cid = image["source_frame"], image["camera_id"]
            witness = image["native_witness"]
            assert witness["active_camera"] == cid and witness["source_frame"] == frame
            assert witness["camera_signature"] == native["fixed_cameras"][cid]
            assert witness["scene_snapshot_before"] == witness["scene_snapshot_after"]
            snapshots = snapshot_by_frame.setdefault(frame, set())
            snapshots.add(witness["scene_snapshot_before"])
            assert len(image["people"]) == 1 and image["people"][0]["id"] == pid
            person = image["people"][0]
            assert set(person["joints"]) == set(rig.order)
            k, transform = camera(witness["camera_signature"])
            cs = next(c for c in clip["stage"]["capture_rig"]["cameras"] if c["id"] == cid)
            for joint, projection in person["joints"].items():
                point = world_by_frame[frame]["joints_world_m"][joint]
                xy, depth = project(point, k, transform)
                projected_error = math.dist(xy, projection["pixel_xy"])
                native_error = math.dist(projection["pixel_xy"], witness["projected_joint_pixels"][pid][joint])
                ideal = ideal_project(point, cs, clip["stage"]["capture_rig"])
                ideal_error = math.dist(projection["pixel_xy"], ideal[:2])
                local_max_projected = max(local_max_projected, projected_error)
                local_max_native = max(local_max_native, native_error)
                local_max_ideal = max(local_max_ideal, ideal_error)
                assert projected_error <= 1e-8 and abs(depth - projection["camera_depth_m"]) <= 1e-10
                assert native_error <= .002 and ideal_error <= .002
                w, h = witness["camera_signature"]["resolution"]
                near, far = witness["camera_signature"]["clip"]
                assert projection["in_image"] is True and 0 <= xy[0] < w and 0 <= xy[1] < h
                assert projection["within_clip"] is True and near <= depth <= far
                minimum_margin = min(minimum_margin, xy[0]/w, 1-xy[0]/w, xy[1]/h, 1-xy[1]/h)
                projection_count += 1
        check(prefix + "one native scene snapshot shared by four views per timestamp",
              len(snapshot_by_frame) == 6 and all(len(s) == 1 for s in snapshot_by_frame.values()))
        check(prefix + "all 24 PNGs decoded and projection inventories complete",
              len(ann["images"]) == cap_report["images"] == 24
              and Counter(i["source_frame"] for i in ann["images"]) == Counter({f: 4 for f in declaration["selected_source_frames"]}))
        check(prefix + "native projection maximum reproduces the report exactly",
              local_max_native == cap_report["maximum_native_projection_error_px"], local_max_native)
        check(prefix + "ideal-rig projection maximum reproduces report exactly",
              local_max_ideal == cap_report["maximum_ideal_rig_projection_error_px"], local_max_ideal)
        check(prefix + "fixed-camera framing margin retained", minimum_margin >= .03, minimum_margin)
        check(prefix + "capture preview bytes reconstruct exactly", core.preview_html(ann) == (root / ann["preview"]["path"]).read_bytes())
        maximum_projection_difference = max(maximum_projection_difference, local_max_projected)
        maximum_native_difference = max(maximum_native_difference, local_max_native)
        maximum_ideal_difference = max(maximum_ideal_difference, local_max_ideal)
        cases.append({"name": name, "person_id": pid, "source_states_checked": len(clip["frames"]),
                      "selected_source_frames": selected["selected_source_frames"],
                      "selected_timestamps_seconds": declaration["selected_timestamps_seconds"],
                      "images": len(ann["images"]), "unique_timestamped_targets": cap_report["unique_3d_joint_positions"],
                      "projections": cap_report["image_joint_projection_checks"],
                      "maximum_recomputed_projection_difference_px": local_max_projected,
                      "maximum_native_witness_error_px": local_max_native,
                      "maximum_ideal_rig_error_px": local_max_ideal,
                      "minimum_joint_image_margin": minimum_margin,
                      "coverage_mean_nearest_rms_m": selected["coverage"]["nearest_rms_m"]["mean"],
                      "coverage_max_nearest_rms_m": selected["coverage"]["max_nearest_rms_m"],
                      "coverage_worst_joint_residual_m": selected["coverage"]["max_joint_residual_m"],
                      "native_blend_sha256": native["blend_sha256"]})
        print("STEP63_RETURN_IMAGES_AND_PROJECTIONS_VERIFIED " + name + " images=24 projections=768", flush=True)

    check("aggregate returned inventories match exact bounded scope",
          png_count == len(captured_image_paths) == 48 and world_target_count == 384
          and projection_count == 1536 and source_states == 2802)
    review = root / "renders/pose_step63/index.html"
    check("atlas review page reconstructs exactly", review_html(plan, captures) == review.read_bytes())
    parser = Links()
    parser.feed(review.read_text())
    links_checked = []
    for link in parser.links:
        url = urlsplit(link)
        if url.scheme or url.netloc or not url.path:
            continue
        target = (review.parent / unquote(url.path)).resolve()
        links_checked.append(target.is_relative_to(root) and target.is_file())
    check("all local atlas links resolve inside returned evidence", all(links_checked), len(links_checked))
    check("final package hash report agrees with returned installed package", report["package_sha256"] == package_manifest)
    failed = [c for c in checks if not c["passed"]]
    result = {
        "schema": "dancemotion.step63.return_review.v1",
        "status": "STEP63_RETURN_EVIDENCE_VERIFIED" if not failed else "STEP63_RETURN_REVIEW_FAILED",
        "visual_approval": "Already explicitly approved by the user in this conversation; not requested again.",
        "native_status": report["status"], "archive_sha256": sha(args.archive),
        "payload_files_hashed": len(payload_hashes), "package_source_files_hashed": len(package_manifest),
        "prior_checkpoint_files_hashed": len(known), "prior_checkpoint_files_not_present": missing,
        "source_states_compared": source_states, "png_images_decoded": png_count,
        "timestamped_joint_targets_recomputed": world_target_count, "image_projections_recomputed": projection_count,
        "maximum_recomputed_projection_difference_px": maximum_projection_difference,
        "maximum_native_projection_witness_error_px": maximum_native_difference,
        "maximum_ideal_rig_projection_error_px": maximum_ideal_difference,
        "cases": cases, "check_group_count": len(checks), "failed_checks": failed,
        "input_files_not_available_for_fresh_hash": sorted(all_input_bindings_missing),
        "limits": [
            "All source states, FK targets, pose selection, coverage, image bytes and projection records were recomputed or compared here.",
            "The original geometry/recording implementations are hash-bound and reused; this is not a second independent FK/body model.",
            "Camera matrix inversion/projection was separately implemented for the numerical label cross-check.",
            "No native Blender rendering, physical simulation, fresh .blend file readback, or fresh scene extraction was run here.",
            "Native .blend bytes were excluded by the return contract; their hash-bound native reports and witnesses were checked.",
            "A six-pose atlas describes these two related source recordings and does not establish broad dance diversity, held-out independence, or learned inference.",
            "The archived pending visual-review field predates the user's explicit approval and is preserved as historical data."
        ],
        "checks": checks,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ["status", "payload_files_hashed", "prior_checkpoint_files_hashed",
                                           "source_states_compared", "png_images_decoded", "timestamped_joint_targets_recomputed",
                                           "image_projections_recomputed", "maximum_native_projection_witness_error_px",
                                           "check_group_count", "failed_checks"]}, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
