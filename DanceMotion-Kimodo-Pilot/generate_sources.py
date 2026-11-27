"""Generate genuine, independently seeded Kimodo SOMA source performances.

The native numerical arrays are kept unchanged.  Validation here establishes
internal kinematic consistency, not physical validity or successful tracking.
Importing this module does not import PyTorch or download model weights.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from importlib import metadata as package_metadata
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np


MODEL_ID = "Kimodo-SOMA-RP-v1.2"
PINNED_COMMIT = "e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954"
SCHEMA_VERSION = 1
POSITION_TOLERANCE_M = 2e-4
ROTATION_TOLERANCE = 2e-4


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=path.name + ".", suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise RuntimeError(f"Cannot read source provenance {path}: {error}") from error


def _requests(config):
    if config.get("model_id") != MODEL_ID:
        raise ValueError(f"This pilot requires the exact model identifier {MODEL_ID}.")
    if config.get("kimodo_commit") != PINNED_COMMIT:
        raise ValueError(f"kimodo_commit must be the reviewed commit {PINNED_COMMIT}.")
    duration = float(config["duration_s"])
    fps = float(config["source_fps"])
    steps = config["num_denoising_steps"]
    if not np.isfinite([duration, fps]).all() or duration <= 0 or fps <= 0:
        raise ValueError("duration_s and source_fps must be finite positive numbers.")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("num_denoising_steps must be a positive integer.")
    if not isinstance(config.get("post_processing"), bool):
        raise ValueError("post_processing must be an explicit boolean.")
    frames = round(duration * fps)
    if frames < 2 or abs(frames - duration * fps) > 1e-8:
        raise ValueError("duration_s must select an integral number of native frames, at least two.")
    requests = []
    family_ids = set()
    for family in config["families"]:
        family_id = family["id"]
        if not isinstance(family_id, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_\-]*", family_id):
            raise ValueError("Each family id must be a safe, nonempty filename component.")
        if family_id in family_ids:
            raise ValueError(f"Duplicate family id: {family_id}")
        family_ids.add(family_id)
        if not isinstance(family.get("prompt"), str) or not family["prompt"].strip():
            raise ValueError(f"A nonempty prompt is required for {family_id}.")
        if not family.get("seeds") or len(set(family["seeds"])) != len(family["seeds"]):
            raise ValueError(f"{family_id} needs distinct seeds for its independent source clips.")
        for i, seed in enumerate(family["seeds"], 1):
            if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
                raise ValueError("Every seed must be an integer in [0, 2**32).")
            person_id = f"dancer_{i:03d}"
            requests.append({"id": f"{family_id}_{person_id}", "family_id": family_id,
                             "person_id": person_id, "prompt": family["prompt"], "seed": seed,
                             "path": f"sources/{family_id}/{person_id}.npz",
                             "metadata_path": f"sources/{family_id}/{person_id}.json",
                             "fps": fps, "num_frames": frames})
    if not requests:
        raise ValueError("At least one source performance is required.")
    return requests


def _package_provenance(kimodo):
    """Verify the actual installed source revision, including editable installs."""
    distribution = package_metadata.distribution("kimodo")
    package_root = Path(kimodo.__file__).resolve().parent
    direct_text = distribution.read_text("direct_url.json")
    direct = json.loads(direct_text) if direct_text else {}
    vcs = direct.get("vcs_info", {})
    revision = vcs.get("commit_id")
    revision_method = "installed direct_url.json" if revision else None
    # Editable checkouts have a file URL rather than PEP 610 VCS information.
    try:
        repository = Path(subprocess.check_output(
            ["git", "-C", str(package_root), "rev-parse", "--show-toplevel"],
            stderr=subprocess.DEVNULL, text=True, timeout=10).strip()).resolve()
        relative = package_root.relative_to(repository)
        subprocess.run(["git", "-C", str(repository), "ls-files", "--error-unmatch",
                        str(relative / "__init__.py")], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
        revision = subprocess.check_output(
            ["git", "-C", str(repository), "rev-parse", "HEAD"], text=True,
            stderr=subprocess.DEVNULL, timeout=10).strip()
        dirty = subprocess.check_output(
            ["git", "-C", str(repository), "status", "--porcelain", "--untracked-files=no", "--",
             str(relative), "pyproject.toml", "setup.py"], text=True,
            stderr=subprocess.DEVNULL, timeout=10).strip()
        if dirty:
            raise RuntimeError("The installed Kimodo checkout has tracked source changes; use the clean pinned install.")
        revision_method = "installed package checkout git HEAD"
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    if revision != PINNED_COMMIT:
        raise RuntimeError(
            f"Cannot verify the installed Kimodo revision as {PINNED_COMMIT}; observed {revision!r}. "
            "Run the supplied pinned installer in its isolated environment.")
    files = {}
    for relative in ("model/kimodo_model.py", "model/load_model.py", "model/registry.py",
                     "skeleton/base.py", "skeleton/definitions.py", "skeleton/kinematics.py",
                     "exports/motion_io.py", "sanitize.py"):
        path = package_root / relative
        if path.is_file():
            files[relative] = _sha256(path)
    return {"package": "kimodo", "package_version": distribution.version,
            "git_commit": revision, "revision_verification": revision_method,
            "source_file_sha256": files}


def _checkpoint_provenance(resolved_name):
    """Inspect the checkpoint directory selected by the reviewed public loader.

    A local-only cache lookup never fetches a second checkpoint. The cached HF
    snapshot revision and file hashes identify the inspected assets explicitly.
    """
    from kimodo.model.registry import get_model_info
    info = get_model_info(resolved_name)
    if info is None or info.display_name != MODEL_ID:
        raise RuntimeError(f"The public loader resolved an unexpected model: {resolved_name}")
    result = {"requested_model_id": MODEL_ID, "resolved_name": resolved_name,
              "huggingface_repo_id": info.repo_id}
    try:
        root = None
        configured = os.environ.get("CHECKPOINT_DIR")
        if configured:
            for name in (info.display_name, resolved_name):
                candidate = Path(configured).expanduser() / name
                if candidate.exists():
                    root = candidate
                    result["resolution"] = "CHECKPOINT_DIR path used by public loader"
                    break
        if root is None:
            from huggingface_hub import snapshot_download
            root = Path(snapshot_download(repo_id=info.repo_id, local_files_only=True))
            result["resolution"] = "local cached snapshot inspected immediately after public loader"
        if root.parent.name == "snapshots":
            result["huggingface_snapshot_revision"] = root.name
        files = {}
        extensions = {".yaml", ".yml", ".json", ".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".p"}
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.suffix.lower() in extensions:
                files[path.relative_to(root).as_posix()] = {"sha256": _sha256(path),
                                                           "bytes": path.stat().st_size}
        result["files"] = files
        result["hashes_available"] = bool(files)
        if not files:
            result["hashes_unavailable_reason"] = "No supported checkpoint/config files found in resolved directory."
    except (OSError, RuntimeError, ValueError) as error:
        result["hashes_available"] = False
        result["hashes_unavailable_reason"] = f"{type(error).__name__}: {error}"
    return result


def _runtime_provenance(torch, model):
    versions = {}
    for name in ("torch", "numpy", "transformers", "huggingface-hub", "peft", "safetensors"):
        try:
            versions[name] = package_metadata.version(name)
        except package_metadata.PackageNotFoundError:
            versions[name] = None
    encoder = model.text_encoder
    component_revisions = {}
    # Transformers records its resolved revision on component configuration.
    for name, component in encoder.named_modules() if hasattr(encoder, "named_modules") else []:
        configuration = getattr(component, "config", None)
        revision = getattr(configuration, "_commit_hash", None)
        if revision:
            component_revisions[name or "root"] = {
                "name_or_path": getattr(configuration, "_name_or_path", None),
                "commit_hash": revision}
    return {"package_versions": versions, "cuda_runtime": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(0),
            "text_encoder_class": f"{type(encoder).__module__}.{type(encoder).__qualname__}",
            "text_encoder_mode": os.environ.get("TEXT_ENCODER_MODE", "auto"),
            "text_encoder_component_revisions": component_revisions,
            "reproducibility_scope": "Per-clip RNG seeds are recorded; cross-device bitwise identity is not asserted."}


def _numpy(value):
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def _skeleton(model):
    skel = model.output_skeleton
    record = {"skeleton_id": str(skel.name), "names": list(skel.bone_order_names),
              "parents": _numpy(skel.joint_parents).astype(int).tolist(),
              "neutral_joints": _numpy(skel.neutral_joints).tolist(), "root_idx": int(skel.root_idx),
              "foot_joint_names": list(skel.foot_joint_names),
              "coordinate_system": "Y-up +Z-forward", "units": "m",
              "neutral_joints_semantics": "Global standard T-pose joint positions; subtract parent to obtain offsets."}
    if record["skeleton_id"] != "somaskel77" or len(record["names"]) != 77:
        raise RuntimeError("Expected the native 77-joint SOMA output skeleton from the pinned model.")
    names, parents = record["names"], record["parents"]
    neutral = np.asarray(record["neutral_joints"])
    if len(set(names)) != len(names) or neutral.shape != (len(names), 3) or not np.isfinite(neutral).all():
        raise RuntimeError("Invalid native skeleton names or neutral positions.")
    if record["root_idx"] != 0 or parents[0] != -1 or any(p < 0 or p >= j for j, p in enumerate(parents[1:], 1)):
        raise RuntimeError("Expected the native topologically ordered SOMA hierarchy with one root.")
    return record


def _validate_motion(arrays, skeleton, frames):
    """Independent NumPy FK check against all native joint positions/rotations."""
    joints = len(skeleton["names"])
    expected = {"posed_joints": (frames, joints, 3), "local_rot_mats": (frames, joints, 3, 3),
                "global_rot_mats": (frames, joints, 3, 3), "root_positions": (frames, 3)}
    for name, shape in expected.items():
        if name not in arrays or arrays[name].shape != shape:
            raise RuntimeError(f"Native {name} must have shape {shape}; got {getattr(arrays.get(name), 'shape', None)}.")
    for name, array in arrays.items():
        if array.dtype.kind not in "biuf" or not np.isfinite(array).all():
            raise RuntimeError(f"Native field {name} must contain finite real numerical values; no pickle/object data accepted.")
    contacts = arrays.get("foot_contacts")
    if contacts is None or contacts.ndim != 2 or contacts.shape[0] != frames:
        raise RuntimeError("Expected a frame-by-channel native foot_contacts array.")
    if contacts.shape[1] == 6:
        contact_names = list(skeleton["foot_joint_names"])
        if contact_names != ["LeftFoot", "LeftToeBase", "LeftToeEnd", "RightFoot", "RightToeBase", "RightToeEnd"]:
            raise RuntimeError("Unexpected SOMA six-channel contact ordering.")
        if not np.array_equal(contacts[:, 1], contacts[:, 2]) or not np.array_equal(contacts[:, 4], contacts[:, 5]):
            raise RuntimeError("Native SOMA toe-end contact copies do not match the reviewed expansion.")
    elif contacts.shape[1] == 4:
        contact_names = ["LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase"]
    else:
        raise RuntimeError(f"Unsupported native contact width: {contacts.shape[1]}")
    local = np.asarray(arrays["local_rot_mats"], dtype=np.float64)
    roots = np.asarray(arrays["root_positions"], dtype=np.float64)
    neutral = np.asarray(skeleton["neutral_joints"], dtype=np.float64)
    global_rots = np.empty_like(local)
    positions = np.empty((frames, joints, 3), dtype=np.float64)
    for j, parent in enumerate(skeleton["parents"]):
        if parent == -1:
            global_rots[:, j] = local[:, j]
            positions[:, j] = roots
        else:
            global_rots[:, j] = global_rots[:, parent] @ local[:, j]
            offset = neutral[j] - neutral[parent]
            positions[:, j] = positions[:, parent] + (global_rots[:, parent] @ offset)
    rotation_error = float(np.max(np.abs(global_rots - arrays["global_rot_mats"])))
    position_error = float(np.max(np.linalg.norm(positions - arrays["posed_joints"], axis=-1)))
    orthogonality = float(np.max(np.abs(local @ np.swapaxes(local, -1, -2) - np.eye(3))))
    determinant = float(np.max(np.abs(np.linalg.det(local) - 1)))
    if position_error > POSITION_TOLERANCE_M or max(rotation_error, orthogonality, determinant) > ROTATION_TOLERANCE:
        raise RuntimeError(f"Native kinematic consistency failed: FK {position_error:.6g} m, rotation {rotation_error:.6g}, "
                           f"orthogonality {orthogonality:.6g}, determinant {determinant:.6g}.")
    return {"passed": True, "native_fk_max_error_m": position_error,
            "native_rotation_max_error": rotation_error, "local_rotation_orthogonality_max_error": orthogonality,
            "local_rotation_determinant_max_error": determinant, "position_tolerance_m": POSITION_TOLERANCE_M,
            "rotation_tolerance": ROTATION_TOLERANCE,
            "scope": "Numerical and native forward-kinematic consistency only; no dynamic-validity claim."}, contact_names


def _source_record(request, digest):
    return {key: request[key] for key in ("id", "family_id", "person_id", "path", "metadata_path", "fps", "num_frames")} | {"sha256": digest}


def generate_sources(config: dict, out: Path) -> dict:
    """Load the pinned model once and generate each requested clip sequentially.

    Complete files are resumed only after matching configuration, provenance,
    checksums, native skeleton, and kinematic checks. A mismatched or incomplete
    pair is never silently reused or overwritten.
    """
    requests = _requests(config)
    out = Path(out)
    configuration_hash = hashlib.sha256(_canonical(config)).hexdigest()
    skeleton_path = out / "sources/skeleton.json"
    existing_skeleton = _read_json(skeleton_path) if skeleton_path.exists() else None
    skeleton_hash = _sha256(skeleton_path) if skeleton_path.exists() else None
    records, metadata_by_id, pending = [], {}, []
    contact_names = None
    for request in requests:
        path, metadata_path = out / request["path"], out / request["metadata_path"]
        if not path.exists() and not metadata_path.exists():
            pending.append(request)
            continue
        if not path.is_file() or not metadata_path.is_file() or existing_skeleton is None:
            raise RuntimeError(f"Incomplete source/provenance pair for {request['id']}; use a new output directory or remove that incomplete pair.")
        provenance = _read_json(metadata_path)
        digest = _sha256(path)
        expected = {"schema_version": SCHEMA_VERSION, "config_sha256": configuration_hash,
                    "source_sha256": digest, "skeleton_sha256": skeleton_hash,
                    "request": request}
        if any(provenance.get(key) != value for key, value in expected.items()):
            raise RuntimeError(f"Existing source {request['id']} has mismatched configuration, provenance, or checksum; it will not be overwritten.")
        if provenance.get("software", {}).get("git_commit") != PINNED_COMMIT:
            raise RuntimeError(f"Existing source {request['id']} was not generated by the pinned Kimodo code.")
        with np.load(path, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        _, observed_names = _validate_motion(arrays, existing_skeleton, request["num_frames"])
        if provenance.get("foot_contact_names") != observed_names or (contact_names is not None and contact_names != observed_names):
            raise RuntimeError("Existing sources have inconsistent foot-contact channel provenance.")
        contact_names = observed_names
        records.append(_source_record(request, digest))
        metadata_by_id[request["id"]] = provenance

    reused_count = len(records)
    if pending:
        try:
            import torch
        except ImportError as error:
            raise RuntimeError("Kimodo source generation requires CUDA PyTorch and an NVIDIA GPU. Run the supplied installer and launcher on the RTX4090 computer; no generated data were substituted.") from error
        if not torch.cuda.is_available():
            raise RuntimeError("Kimodo source generation requires an available CUDA GPU. CUDA is unavailable in this Python environment; no generated data were substituted.")
        try:
            import kimodo
            from kimodo import load_model
            from kimodo.exports.motion_io import save_kimodo_npz
            from kimodo.tools import disable_tf32, seed_everything
            from kimodo.sanitize import sanitize_text
        except ImportError as error:
            raise RuntimeError("The pinned Kimodo installation or one of its dependencies is missing; run the supplied installer.") from error
        software = _package_provenance(kimodo)
        disable_tf32()
        print(f"Loading {MODEL_ID} once on CUDA for {len(pending)} remaining source clips.", flush=True)
        model, resolved_name = load_model(MODEL_ID, device="cuda", return_resolved_name=True)
        actual_fps = float(model.fps)
        if not np.isfinite(actual_fps) or abs(actual_fps - float(config["source_fps"])) > 1e-8:
            raise RuntimeError(f"Actual model rate is {actual_fps} Hz, but source_fps is {config['source_fps']}; native data will not be relabelled or resampled.")
        skeleton = _skeleton(model)
        if existing_skeleton is not None and _canonical(existing_skeleton) != _canonical(skeleton):
            raise RuntimeError("The installed model's skeleton differs from the previously saved native skeleton.")
        checkpoints = _checkpoint_provenance(resolved_name)
        runtime = _runtime_provenance(torch, model)
        for previous in metadata_by_id.values():
            if previous.get("software") != software or previous.get("checkpoints") != checkpoints:
                raise RuntimeError("The installed code/checkpoint provenance differs from existing sources; use a new output directory.")
        if existing_skeleton is None:
            _write_json(skeleton_path, skeleton)
            skeleton_hash = _sha256(skeleton_path)
        for number, request in enumerate(pending, 1):
            print(f"[{number}/{len(pending)}] Generating {request['id']} with seed {request['seed']}.", flush=True)
            seed_everything(request["seed"], deterministic=True)
            batch = model(prompts=request["prompt"], num_frames=request["num_frames"],
                          num_denoising_steps=config["num_denoising_steps"], num_samples=1,
                          multi_prompt=False, constraint_lst=[], cfg_type="separated", cfg_weight=[2.0, 2.0],
                          return_numpy=True, first_heading_angle=0.0, post_processing=config["post_processing"])
            arrays = {}
            for key, value in batch.items():
                array = _numpy(value)
                arrays[key] = array[0] if array.ndim > 0 and array.shape[0] == 1 else array
            checks, observed_names = _validate_motion(arrays, skeleton, request["num_frames"])
            if contact_names is not None and contact_names != observed_names:
                raise RuntimeError("The model emitted inconsistent foot-contact channel layouts across source clips.")
            contact_names = observed_names
            path, metadata_path = out / request["path"], out / request["metadata_path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.stem + ".", suffix=".npz", delete=False) as handle:
                temporary = Path(handle.name)
            try:
                save_kimodo_npz(str(temporary), arrays)
                digest = _sha256(temporary)
                provenance = {"schema_version": SCHEMA_VERSION, "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                              "config_sha256": configuration_hash, "request": request, "source_sha256": digest,
                              "skeleton_sha256": skeleton_hash, "model_id": MODEL_ID, "fps": actual_fps,
                              "effective_prompt": sanitize_text(request["prompt"]),
                              "num_frames": request["num_frames"], "duration_s": config["duration_s"],
                              "last_sample_time_s": (request["num_frames"] - 1) / actual_fps,
                              "software": software, "checkpoints": checkpoints, "runtime": runtime,
                              "generation": {"num_samples": 1, "multi_prompt": False, "num_denoising_steps": config["num_denoising_steps"],
                                             "cfg_type": "separated", "cfg_weight": [2.0, 2.0], "first_heading_angle_rad": 0.0,
                                             "post_processing": config["post_processing"], "root_margin_m": 0.04,
                                             "seed_everything_deterministic": True, "tf32_disabled": True},
                              "foot_contact_names": contact_names,
                              "foot_contacts_semantics": "Native model-predicted contact labels, not measured forces; in six-channel SOMA output each toe-end copies its toe-base channel.",
                              "native_array_shapes": {key: list(value.shape) for key, value in arrays.items()},
                              "native_array_dtypes": {key: str(value.dtype) for key, value in arrays.items()},
                              "validation": checks}
                os.replace(temporary, path)
                _write_json(metadata_path, provenance)
            finally:
                temporary.unlink(missing_ok=True)
            records.append(_source_record(request, digest))
        del model

    order = {request["id"]: i for i, request in enumerate(requests)}
    records.sort(key=lambda record: order[record["id"]])
    return {"schema_version": SCHEMA_VERSION, "config_sha256": configuration_hash,
            "model_id": MODEL_ID, "kimodo_commit": PINNED_COMMIT,
            "skeleton_path": "sources/skeleton.json", "skeleton_sha256": skeleton_hash,
            "foot_contact_names": contact_names, "sources": records,
            "generated_count": len(pending), "reused_count": reused_count,
            "generation_executed_this_call": bool(pending),
            "validation_scope": "Native numerical and kinematic checks; physical tracking and contact-force validation remain separate."}
