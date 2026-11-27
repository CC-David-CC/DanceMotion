#!/usr/bin/env python3
"""Capture the verified DanceMotion interfaces needed for the first RGB observer.

Run from ~/Projects/DanceMotion:
    python3 ~/Downloads/dancemotion_step30_prepare.py

Reads explicitly named project source/tests/docs, the completed Step 29 report,
its source and observations, and six RGB images (front/diagonal at 1,37,73).
Writes ONE create-only ZIP under data/. Does not install/import ML packages,
render, train, edit source, use the network, or copy environment variables.
The selected images are interface/debug evidence, NOT a training/test split.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import struct
import sys
import zipfile

SOURCE_NAMES = (
    "kinematics.py", "body_geometry.py", "shoe_geometry.py", "surface_geometry.py",
    "contact.py", "foot_states.py", "make_pose_scene.py", "make_releve_sequence.py",
    "make_occlusion_sequence.py", "render_scene.py", "scene_contract.py",
    "camera_geometry.py", "first_surface.py", "mesh_rays.py",
    "verify_scene_observations.py", "verify_releve_sequence.py",
    "verify_occlusion_sequence.py", "orthographic_lift.py", "run_lifting_baseline.py",
    "encode_releve_sequence.py",
)
TEST_NAMES = (
    "test_kinematics.py", "test_contact.py", "test_inversion.py", "test_body_geometry.py",
    "test_handstand.py", "test_anatomical_axes.py", "test_feet.py",
    "test_shoe_geometry.py", "test_shoe_surface.py", "test_foot_states.py",
    "test_surface_geometry.py", "test_scene_projection.py", "test_shoe_views.py",
    "test_scene_contract.py", "test_releve_sequence.py", "test_releve_observations.py",
    "test_orthographic_lift.py", "test_lifting_baseline.py", "test_first_surface.py",
    "test_mesh_rays.py", "test_occlusion_sequence.py", "test_occlusion_observations.py",
)
DOC_NAMES = ("step27.md", "step28.md", "step29.md", "step29_fix.md")
SAMPLE_FRAMES = (1, 37, 73)
SAMPLE_CAMERAS = ("front", "diagonal")
MAX_READ_BYTES = 256 * 1024 * 1024
MAX_BUNDLE_BYTES = 64 * 1024 * 1024


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, indent=2, allow_nan=False, sort_keys=True) + "\n").encode()


def inside(root: Path, relative: str) -> Path:
    require(isinstance(relative, str) and bool(relative), "Expected a project-relative path")
    posix = PurePosixPath(relative)
    require(not posix.is_absolute() and ".." not in posix.parts and "\\" not in relative,
            f"Unsafe project path: {relative}")
    current = root
    for part in posix.parts:
        current = current / part
        require(not current.is_symlink(), f"Refusing symlink: {relative}")
    require(current.resolve().is_relative_to(root), f"Path escapes project: {relative}")
    return current


def read_file(root: Path, relative: str) -> bytes:
    path = inside(root, relative)
    require(path.is_file(), f"Required file missing: {relative}")
    require(path.stat().st_size <= MAX_READ_BYTES, f"File exceeds 256 MiB capture limit: {relative}")
    return path.read_bytes()


def environment() -> dict:
    versions = {}
    for name in ("torch", "torchvision", "numpy", "Pillow", "safetensors"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "python_executable": sys.executable,
        "platform": sys.platform,
        "machine": platform.machine(),
        "distribution_metadata_for_this_interpreter": versions,
        "uv_on_path": shutil.which("uv") is not None,
        "blender_on_path": shutil.which("blender") is not None,
        "limitations": [
            "Distribution metadata does not prove imports, CUDA availability, or training readiness.",
            "Other Python environments and remote machines are not inspected.",
            "No training library is imported and no GPU allocation is attempted.",
        ],
    }


def capture(project: Path, output_name: str = "observer_step30_preflight") -> tuple[Path, dict]:
    root = project.expanduser().resolve()
    require(root.is_dir(), "Project directory does not exist")
    require(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", output_name) is not None,
            "Output name must be filename-safe")
    destination = inside(root, f"data/{output_name}.zip")
    require(destination.parent.is_dir(), "Project data/ directory is missing")
    require(not destination.exists(), f"Output already exists: {destination}; use a new --output-name")

    payloads: dict[str, bytes] = {}
    records: dict[str, dict] = {}

    def add(relative: str, raw: bytes | None = None) -> bytes:
        require(relative not in payloads, f"Duplicate capture path: {relative}")
        if raw is None:
            raw = read_file(root, relative)
        payloads[relative] = raw
        records[relative] = {"bytes": len(raw), "sha256": sha(raw)}
        require(sum(len(x) for x in payloads.values()) <= MAX_BUNDLE_BYTES,
                "Capture exceeds 64 MiB; no ZIP written")
        return raw

    print("Checking the completed Step 29 evidence...", flush=True)
    report_raw = read_file(root, "data/occlusion_sequence_report.json")
    report = json.loads(report_raw)
    require(report.get("schema") == "dancemotion.occlusion_observation_report.v1",
            "Unexpected Step 29 report schema")
    require(report.get("status") == "OCCLUSION_SEQUENCE_VERIFIED"
            and report.get("complete_sequence") is True, "A complete verified Step 29 report is required")
    require(report.get("source_frame_count") == report.get("rendered_frame_count") == 96,
            "Expected the verified 96-frame fixture")

    observation_path = "data/occlusion_sequence_observations.json"
    observation_raw = read_file(root, observation_path)
    require(sha(observation_raw) == report.get("observations_sha256"),
            "Observations do not match the completed report's SHA-256")
    observation = json.loads(observation_raw)
    require(observation.get("schema") == "dancemotion.observation.v2", "Unexpected observation schema")
    require(observation.get("surface_ray_semantics", {}).get("schema") == "dancemotion.first_surface.v2",
            "Expected repaired Step 29 ray semantics")
    source_path = observation.get("source_manifest")
    require(source_path == "data/occlusion_sequence.json" == report.get("source_manifest"),
            "Unexpected Step 29 source manifest")
    source_raw = read_file(root, source_path)
    require(sha(source_raw) == observation.get("source_sha256") == report.get("source_sha256"),
            "Source manifest differs from recorded evidence")
    source = json.loads(source_raw)
    require(source.get("schema") == "dancemotion.scene.v1", "Unexpected source schema")
    require(source.get("fps") == observation.get("fps") == report.get("fps") == 24,
            "Expected the existing 24 fps fixture")
    require([f.get("frame") for f in source.get("frames", [])] == list(range(1, 97)),
            "Source frame coverage differs")
    frames = observation.get("frames", [])
    require([f.get("frame") for f in frames] == list(range(1, 97)), "Observation frame coverage differs")
    cameras = observation.get("cameras", {})
    require(all(name in cameras for name in SAMPLE_CAMERAS), "Missing front/diagonal calibration")

    add("data/occlusion_sequence_report.json", report_raw)
    add(source_path, source_raw)
    selected = []
    for number in SAMPLE_FRAMES:
        frame = frames[number - 1]
        require(frame.get("sample_index") == number - 1
                and abs(frame.get("time_seconds", -1) - (number - 1) / 24) < 1e-12,
                f"Invalid source timestamp at frame {number}")
        item = copy.deepcopy(frame)
        item["views"] = {}
        for name in SAMPLE_CAMERAS:
            view = frame.get("views", {}).get(name)
            require(isinstance(view, dict), f"Missing {name}, frame {number}")
            image_path = view.get("image")
            require(isinstance(image_path, str)
                    and PurePosixPath(image_path).parts[:2] == ("renders", "occlusion_sequence")
                    and PurePosixPath(image_path).name == f"{name}_{number:04d}.png",
                    "Unexpected sample image destination")
            raw = read_file(root, image_path)
            require(sha(raw) == view.get("sha256"), f"Image hash mismatch: {image_path}")
            require(len(raw) >= 33 and raw[:8] == b"\x89PNG\r\n\x1a\n"
                    and raw[8:12] == struct.pack(">I", 13) and raw[12:16] == b"IHDR",
                    f"Invalid PNG header: {image_path}")
            require(list(struct.unpack(">II", raw[16:24])) == cameras[name].get("resolution"),
                    f"Image dimensions disagree with calibration: {image_path}")
            add(image_path, raw)
            item["views"][name] = view
        selected.append(item)

    excerpt = {
        "schema": "dancemotion.interface_capture.v1",
        "purpose": "Debug/interface evidence only; not a dataset split or training acceptance",
        "original_observations_path": observation_path,
        "original_observations_sha256": sha(observation_raw),
        "fps": observation["fps"],
        "source_manifest": source_path,
        "source_sha256": sha(source_raw),
        "rig": observation["rig"],
        "surface_geometry": observation["surface_geometry"],
        "surface_ray_semantics": observation["surface_ray_semantics"],
        "cameras": {name: cameras[name] for name in SAMPLE_CAMERAS},
        "camera_scope": {name: observation["camera_scope"][name] for name in SAMPLE_CAMERAS},
        "renderer_recorded": observation.get("renderer"),
        "frames": selected,
        "limitations": [
            "Contains privileged truth; this entire bundle must not be fed into an RGB inference interface.",
            "Only six image hashes and PNG headers are checked here; this is not a rerun of the numerical verifier.",
            "Sparse excerpt is deliberately not a complete dancemotion.observation.v2 document.",
        ],
    }
    payloads["capture/observation_excerpt.json"] = json_bytes(excerpt)
    print("Capturing current source, tests, and six RGB images...", flush=True)
    for dirname, names in (("src", SOURCE_NAMES), ("tests", TEST_NAMES), ("docs", DOC_NAMES)):
        for name in names:
            add(f"{dirname}/{name}")
    env = environment()
    payloads["capture/environment.json"] = json_bytes(env)
    metadata = {
        "schema": "dancemotion.observer_preflight.v1",
        "status": "OBSERVER_PREFLIGHT_CAPTURED",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "sample_frames": list(SAMPLE_FRAMES),
        "sample_cameras": list(SAMPLE_CAMERAS),
        "sample_images": 6,
        "source_files": len(SOURCE_NAMES),
        "test_files": len(TEST_NAMES),
        "original_observations_sha256": sha(observation_raw),
        "files_copied_from_project": records,
        "scope": "Byte integrity and interface capture, not numerical revalidation or model training",
    }
    payloads["capture/manifest.json"] = json_bytes(metadata)
    payloads["README.txt"] = (
        "DanceMotion observer preflight: interface evidence, NOT training data.\n\n"
        "src/, tests/, docs/: current explicitly named project files.\n"
        "data/: completed Step 29 report and source manifest.\n"
        "renders/: six original RGB sample images, not annotated overlays.\n"
        "capture/observation_excerpt.json: original calibration/labels for those samples.\n"
        "capture/environment.json: metadata for the Python interpreter used to capture.\n"
        "capture/manifest.json: hashes of every copied project file.\n\n"
        "The full observations file, full render set, .blend files, model weights,\n"
        "environment variables, credentials, Git history, and external folders\n"
        "are not copied. This bundle contains simulator truth and must not be\n"
        "used wholesale as model inference input. It is not a train/validation/test split.\n"
    ).encode()
    require(sum(len(raw) for raw in payloads.values()) <= MAX_BUNDLE_BYTES, "Capture exceeds 64 MiB")
    # Reject concurrent changes to all copied evidence and the large source observations.
    print("Rechecking captured files before writing the ZIP...", flush=True)
    for relative, info in records.items():
        require(sha(read_file(root, relative)) == info["sha256"], f"File changed during capture: {relative}")
    require(sha(read_file(root, observation_path)) == sha(observation_raw), "Observations changed during capture")
    # Exclusive create cannot overwrite a prior capture. On a write failure, remove
    # only the new incomplete archive; no source file is ever opened for writing.
    created = False
    try:
        with destination.open("xb") as output:
            created = True
            with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
                for relative, raw in sorted(payloads.items()):
                    archive.writestr(relative, raw)
        with zipfile.ZipFile(destination) as archive:
            require(archive.testzip() is None, "ZIP integrity check failed")
            require(set(archive.namelist()) == set(payloads), "ZIP inventory differs")
            for name, expected in payloads.items():
                require(archive.read(name) == expected, f"ZIP content differs: {name}")
    except BaseException:
        if created:
            destination.unlink(missing_ok=True)
        raise
    return destination, env


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--output-name", default="observer_step30_preflight")
    args = parser.parse_args()
    try:
        destination, env = capture(args.project, args.output_name)
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as exc:
        print(f"OBSERVER_PREFLIGHT_STOPPED: {exc}", file=sys.stderr)
        return 1
    print("OBSERVER_PREFLIGHT_CAPTURED")
    print("Python:", env["python_version"])
    print("Installed distribution metadata:", json.dumps(env["distribution_metadata_for_this_interpreter"], sort_keys=True))
    print("Frames: 1, 37, 73 | Cameras: front, diagonal | RGB images: 6")
    print("ZIP:", destination)
    print("ZIP bytes:", destination.stat().st_size)
    print("ZIP SHA256:", sha(destination.read_bytes()))
    print("No rendering, training, dependency installation, or source changes performed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
