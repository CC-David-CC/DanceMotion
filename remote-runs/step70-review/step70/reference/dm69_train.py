"""Two real PyTorch processes for one deliberately bounded RGB overfit run.

CLI: --input INPUT --output RESULTS --phase first|resume --device cuda:0|cpu

dm69_data.decode(INPUT) supplies these keys, all in the same sample order:
  images: uint8 NumPy array [20, 360, 640, 3], resized original RGB;
  targets_xy: float64 NumPy array [20, 32, 2], continuous native pixel labels;
  rows: original target metadata rows; sensors: original minimal sensor rows;
  experiment: the immutable experiment document.
Only the image tensor is passed to the model.  Targets are supplied to the loss.

Phase first performs updates 1..1000, saves midpoint.pt, then performs a single
reference update 1001.  A fresh phase-resume process reloads midpoint.pt, checks
its predictions, independently repeats update 1001, compares its full numerical
model/optimizer/RNG state to the reference, then continues through update 2000.
Thus the fitted trajectory has 2000 updates and the recovery control adds one
duplicate update.  No checkpoint is selected using a validation/test split.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
import traceback
from typing import Any

# This must be in place before CUDA is initialized.  An explicitly supplied
# environment is retained and recorded; deterministic-algorithm errors surface.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from dm69_data import decode
from dm69_model import MODEL_SPEC, build_model


CHECKPOINT_SCHEMA = "dancemotion.step69.training_checkpoint.v1"
PREDICTION_SCHEMA = "dancemotion.step69.predictions.v1"
NUMERICAL_ATOL = 1e-7
NUMERICAL_RTOL = 1e-6
FIXED_CONFIG = {
    "seed": 69,
    "input_size": [640, 360],
    "source_size": [1280, 720],
    "steps": 2000,
    "midpoint_step": 1000,
    "learning_rate": 0.001,
    "batch_size": 20,
    "optimizer": "Adam",
    "betas": [0.9, 0.999],
    "eps": 1e-8,
    "weight_decay": 0.0,
    "foreach": False,
    "fused": False,
    "dtype": "float32",
    "loss": "mean_squared_error_of_xy_divided_by_native_image_width",
    "augmentation": False,
    "early_stopping": False,
    "checkpoint_selection": "fixed_update_count",
    "resume_comparison_atol": NUMERICAL_ATOL,
    "resume_comparison_rtol": NUMERICAL_RTOL,
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value: Any) -> None:
    raw = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def input_bindings(input_root: Path) -> dict:
    """Bind actual input bytes, including the source annotations, in each phase."""
    files = {}
    for path in sorted(input_root.rglob("*")):
        require(not path.is_symlink(), "An input path became a symbolic link")
        if path.is_file():
            files[path.relative_to(input_root).as_posix()] = sha256(path)
    require(all(name in files for name in ("experiment.json", "sensors.json", "targets.json")),
            "The training input metadata is incomplete")
    payload = json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {"files_sha256": files, "digest": hashlib.sha256(payload).hexdigest()}


def implementation_bindings() -> dict[str, str]:
    folder = Path(__file__).resolve().parent
    return {name: sha256(folder / name) for name in ("dm69_model.py", "dm69_train.py", "dm69_data.py")}


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def setup_runtime(device_name: str) -> tuple[torch.device, dict]:
    """Configure this fresh worker and return its actually observed environment."""
    require(device_name in ("cpu", "cuda:0"), "Choose cpu or cuda:0 explicitly")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(device_name)
    if device.type == "cuda":
        require(torch.cuda.is_available(), "CUDA was requested but this interpreter cannot use CUDA; no CPU fallback was used")
        torch.cuda.set_device(device)
    torch.manual_seed(FIXED_CONFIG["seed"])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    import PIL
    runtime = {
        "schema": "dancemotion.step69.training_runtime.v1",
        "pid": os.getpid(),
        "python_executable": sys.executable,
        "python_version": sys.version,
        "platform": platform.platform(),
        "torch_version": str(torch.__version__),
        "numpy_version": np.__version__,
        "pillow_version": PIL.__version__,
        "device": str(device),
        "cuda_build": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "intraop_threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "mixed_precision": False,
        "torch_compile": False,
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        runtime["gpu"] = {"name": props.name, "compute_capability": [props.major, props.minor],
                          "total_memory_bytes": props.total_memory}
    return device, runtime


def load_tensors(input_root: Path, device: torch.device) -> tuple[dict, torch.Tensor, torch.Tensor]:
    data = decode(input_root)
    exp = data["experiment"]
    require(exp.get("purpose") == "pipeline_overfit_diagnostic", "This worker only implements the declared fitting diagnostic")
    for key in ("seed", "input_size", "source_size", "steps", "midpoint_step", "learning_rate"):
        require(exp.get(key) == FIXED_CONFIG[key], f"The frozen training setting changed: {key}")
    require(len(exp["joint_names"]) == 32 and len(set(exp["joint_names"])) == 32, "Expected 32 ordered joints")
    raw = data["images"]
    labels = data["targets_xy"]
    require(isinstance(raw, np.ndarray) and raw.dtype == np.uint8 and raw.shape == (20, 360, 640, 3),
            "Expected twenty resized RGB images")
    require(isinstance(labels, np.ndarray) and labels.dtype == np.float64 and labels.shape == (20, 32, 2)
            and np.isfinite(labels).all(), "Expected twenty complete finite native-pixel pose targets")
    ids = [row["sample_id"] for row in data["rows"]]
    require(len(ids) == 20 and len(set(ids)) == 20 and ids == [row["sample_id"] for row in data["sensors"]],
            "Image and target sample ordering differ")
    rgb = torch.from_numpy(np.ascontiguousarray(raw)).permute(0, 3, 1, 2).contiguous().to(device=device, dtype=torch.float32)
    rgb.div_(255.0)
    # Both axes use ONE scale, preserving isotropic native-pixel squared error.
    target = torch.from_numpy(np.ascontiguousarray(labels / float(exp["source_size"][0]), dtype=np.float32)).to(device)
    require(torch.isfinite(rgb).all().item() and torch.isfinite(target).all().item(), "Nonfinite training tensors")
    return data, rgb, target


def predict_normalized(model: torch.nn.Module, images: torch.Tensor) -> torch.Tensor:
    previous_mode = model.training
    model.eval()
    with torch.no_grad():
        result = model(images).detach().cpu().clone()
    model.train(previous_mode)
    require(result.dtype == torch.float32 and tuple(result.shape) == (images.shape[0], 32, 2)
            and torch.isfinite(result).all().item(), "Invalid image-only model predictions")
    return result


def prediction_record(pred_norm: torch.Tensor, sample_ids: list[str], source_width: int, step: int) -> dict:
    require(tuple(pred_norm.shape) == (len(sample_ids), 32, 2), "Prediction sample count differs")
    native = pred_norm.detach().cpu().to(torch.float64) * source_width
    require(torch.isfinite(native).all().item(), "Nonfinite prediction record")
    return {"schema": PREDICTION_SCHEMA, "step": step,
            "coordinate_system": "continuous_top_left_image_edge_xy; pixel(i,j)_center=(i+0.5,j+0.5)",
            "normalization_width_px": source_width,
            "rows": [{"sample_id": sid, "pixel_xy": xy} for sid, xy in zip(sample_ids, native.tolist())]}


def pixel_metrics(pred_norm: torch.Tensor, targets_xy: np.ndarray, source_width: int) -> dict:
    prediction = pred_norm.detach().cpu().to(torch.float64).numpy() * source_width
    error = np.sqrt(np.sum((prediction - targets_xy) ** 2, axis=-1))
    require(np.isfinite(error).all(), "Nonfinite native-pixel errors")
    return {"joint_observation_count": int(error.size), "mean_pixel_error": float(error.mean()),
            "median_pixel_error": float(np.median(error)), "p95_pixel_error": float(np.quantile(error, .95)),
            "max_pixel_error": float(error.max())}


def cpu_tree(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        if value.is_floating_point():
            require(torch.isfinite(value).all().item(), "Nonfinite checkpoint tensor")
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(item) for item in value)
    require(value is None or isinstance(value, (str, bool, int, float)), "Unexpected checkpoint object type")
    if isinstance(value, float):
        require(math.isfinite(value), "Nonfinite checkpoint scalar")
    return value


def rng_state(device: torch.device) -> dict:
    return {"cpu": torch.get_rng_state().cpu().clone(),
            "selected_cuda": torch.cuda.get_rng_state(device).cpu().clone() if device.type == "cuda" else None}


def restore_rng(state: dict, device: torch.device) -> None:
    require(set(state) == {"cpu", "selected_cuda"}, "Invalid checkpoint RNG structure")
    torch.set_rng_state(state["cpu"].cpu())
    if device.type == "cuda":
        require(isinstance(state["selected_cuda"], torch.Tensor), "Missing selected CUDA RNG state")
        torch.cuda.set_rng_state(state["selected_cuda"].cpu(), device)
    else:
        require(state["selected_cuda"] is None, "Cannot resume a CUDA checkpoint as a CPU experiment")


def compare_tree(expected: Any, actual: Any, *, atol: float = NUMERICAL_ATOL,
                 rtol: float = NUMERICAL_RTOL) -> dict:
    """Compare numerical state, not serialization byte layout or tensor devices."""
    report = {"atol": atol, "rtol": rtol, "tensor_count": 0, "tensor_elements": 0,
              "max_absolute_tensor_difference": 0.0, "all_values_within_tolerance": True}

    def walk(left: Any, right: Any, path: str) -> None:
        if isinstance(left, torch.Tensor):
            require(isinstance(right, torch.Tensor) and left.shape == right.shape and left.dtype == right.dtype,
                    f"Checkpoint tensor shape/dtype differs at {path}")
            a, b = left.detach().cpu(), right.detach().cpu()
            report["tensor_count"] += 1
            report["tensor_elements"] += a.numel()
            if a.is_floating_point():
                require(torch.isfinite(a).all().item() and torch.isfinite(b).all().item(), f"Nonfinite checkpoint tensor at {path}")
                delta = float((a.to(torch.float64) - b.to(torch.float64)).abs().max().item()) if a.numel() else 0.0
                report["max_absolute_tensor_difference"] = max(report["max_absolute_tensor_difference"], delta)
                require(torch.allclose(a, b, atol=atol, rtol=rtol), f"Checkpoint numerical state differs at {path}: maximum absolute difference {delta}")
            else:
                require(torch.equal(a, b), f"Checkpoint discrete state differs at {path}")
        elif isinstance(left, dict):
            require(isinstance(right, dict) and left.keys() == right.keys(), f"Checkpoint mapping differs at {path}")
            for key in left:
                walk(left[key], right[key], f"{path}/{key}")
        elif isinstance(left, (list, tuple)):
            require(type(left) is type(right) and len(left) == len(right), f"Checkpoint sequence differs at {path}")
            for index, (a, b) in enumerate(zip(left, right)):
                walk(a, b, f"{path}/{index}")
        else:
            require(type(left) is type(right) and left == right, f"Checkpoint scalar differs at {path}")

    walk(expected, actual, "state")
    return report


def optimizer_for(model: torch.nn.Module) -> torch.optim.Optimizer:
    return torch.optim.Adam(model.parameters(), lr=FIXED_CONFIG["learning_rate"],
                            betas=tuple(FIXED_CONFIG["betas"]), eps=FIXED_CONFIG["eps"],
                            weight_decay=0.0, foreach=False, fused=False)


def update(model: torch.nn.Module, optimizer: torch.optim.Optimizer, images: torch.Tensor,
           targets: torch.Tensor) -> dict:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    prediction = model(images)
    loss = (prediction - targets).square().mean()
    require(torch.isfinite(loss).item(), "Nonfinite training loss")
    loss.backward()
    gradients = [parameter.grad for parameter in model.parameters()]
    require(all(gradient is not None for gradient in gradients), "A trainable parameter has no loss gradient")
    require(torch.stack([torch.isfinite(gradient).all() for gradient in gradients]).all().item(), "Nonfinite model gradients")
    gradient_norm = float(torch.stack([gradient.detach().to(torch.float64).square().sum() for gradient in gradients]).sum().sqrt().item())
    optimizer.step()
    require(torch.stack([torch.isfinite(parameter).all() for parameter in model.parameters()]).all().item(), "Nonfinite updated model parameters")
    return {"loss_before_update_normalized_mse": float(loss.detach().item()), "gradient_l2_norm": gradient_norm}


def checkpoint_record(model: torch.nn.Module, optimizer: torch.optim.Optimizer, device: torch.device,
                      predictions: torch.Tensor, step: int, bindings: dict, code: dict,
                      runtime: dict, sample_ids: list[str]) -> dict:
    return {"schema": CHECKPOINT_SCHEMA, "step": step, "config": FIXED_CONFIG, "model_spec": MODEL_SPEC,
            "model_state": cpu_tree(model.state_dict()), "optimizer_state": cpu_tree(optimizer.state_dict()),
            "rng_state": rng_state(device), "prediction_normalized": predictions.cpu().clone(),
            "input_bindings": bindings, "implementation_sha256": code, "runtime": runtime,
            "sample_ids": sample_ids}


def save_checkpoint(path: Path, checkpoint: dict) -> dict:
    with path.open("xb") as stream:
        torch.save(checkpoint, stream)
        stream.flush()
        os.fsync(stream.fileno())
    return {"path": path.name, "sha256": sha256(path), "bytes": path.stat().st_size,
            "step": checkpoint["step"]}


def load_checkpoint(path: Path, *, bindings: dict, code: dict, sample_ids: list[str], step: int) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    require(checkpoint.get("schema") == CHECKPOINT_SCHEMA and checkpoint.get("step") == step,
            "Unexpected checkpoint schema or update number")
    require(checkpoint.get("config") == FIXED_CONFIG and checkpoint.get("model_spec") == MODEL_SPEC,
            "Checkpoint architecture/optimization settings differ")
    require(checkpoint.get("input_bindings") == bindings and checkpoint.get("implementation_sha256") == code,
            "Checkpoint input or implementation bindings differ")
    require(checkpoint.get("sample_ids") == sample_ids, "Checkpoint sample order differs")
    return checkpoint


def compare_environment(previous: dict, current: dict) -> None:
    keys = ("python_executable", "python_version", "torch_version", "numpy_version", "pillow_version", "device",
            "cuda_build", "cudnn_version", "deterministic_algorithms", "cudnn_benchmark", "cudnn_deterministic",
            "cudnn_allow_tf32", "float32_matmul_precision", "CUBLAS_WORKSPACE_CONFIG", "CUDA_VISIBLE_DEVICES",
            "intraop_threads", "interop_threads", "mixed_precision", "torch_compile", "gpu")
    for key in keys:
        require(previous.get(key) == current.get(key), f"Resume environment differs: {key}")


def memory_record(device: torch.device) -> dict:
    if device.type != "cuda":
        return {"cuda_peak_allocated_bytes": None, "cuda_peak_reserved_bytes": None}
    sync(device)
    return {"cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}


def run_phase(input_root: Path, output: Path, phase: str, device_name: str) -> None:
    wall_start = time.perf_counter()
    require(input_root.is_dir() and output.is_dir(), "Input and result directories must already exist")
    report_path = output / f"{phase}_report.json"
    require(not report_path.exists() and not (output / f"{phase}_runtime.json").exists(), "The phase output already exists")
    bindings, code = input_bindings(input_root), implementation_bindings()
    device, runtime = setup_runtime(device_name)
    write_json(output / f"{phase}_runtime.json", runtime)
    data, images, targets = load_tensors(input_root, device)
    sample_ids = [row["sample_id"] for row in data["rows"]]
    source_width = data["experiment"]["source_size"][0]
    model = build_model().to(device)
    optimizer = optimizer_for(model)
    curve_path = output / f"curve_{phase}.jsonl"
    first_update_checks = None

    def record_prediction(name: str, pred: torch.Tensor, step: int) -> None:
        write_json(output / name, prediction_record(pred, sample_ids, source_width, step))

    with curve_path.open("x", encoding="utf-8") as curve:
        def log_step(step: int, update_info: dict | None, pred: torch.Tensor) -> None:
            row = {"step": step, "elapsed_seconds_in_worker": time.perf_counter() - wall_start,
                   **pixel_metrics(pred, data["targets_xy"], source_width)}
            if update_info is not None:
                row.update(update_info)
            curve.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            curve.flush()
            print(f"STEP69_FIT phase={phase} step={step}/{FIXED_CONFIG['steps']} "
                  f"mean_px={row['mean_pixel_error']:.6f} max_px={row['max_pixel_error']:.6f}", flush=True)

        if phase == "first":
            initial_state = cpu_tree(model.state_dict())
            initial_prediction = predict_normalized(model, images)
            record_prediction("initial_predictions.json", initial_prediction, 0)
            log_step(0, None, initial_prediction)
            sync(device)
            fit_start = time.perf_counter()
            for step in range(1, FIXED_CONFIG["midpoint_step"] + 1):
                info = update(model, optimizer, images, targets)
                if step == 1:
                    changed = [name for name, value in model.state_dict().items()
                               if not torch.equal(initial_state[name], value.detach().cpu())]
                    require(info["gradient_l2_norm"] > 0.0 and bool(changed), "The first real update did not learn any parameter change")
                    first_update_checks = {"finite_nonzero_gradient": True, "gradient_l2_norm": info["gradient_l2_norm"],
                                           "changed_parameter_tensors": changed}
                    del initial_state
                if step == 1 or step % 100 == 0:
                    log_step(step, info, predict_normalized(model, images))
            sync(device)
            fit_seconds = time.perf_counter() - fit_start
            midpoint_prediction = predict_normalized(model, images)
            midpoint = checkpoint_record(model, optimizer, device, midpoint_prediction, 1000, bindings, code, runtime, sample_ids)
            midpoint_file = save_checkpoint(output / "midpoint.pt", midpoint)
            record_prediction("midpoint_predictions.json", midpoint_prediction, 1000)
            reference_info = update(model, optimizer, images, targets)
            reference_prediction = predict_normalized(model, images)
            reference = checkpoint_record(model, optimizer, device, reference_prediction, 1001, bindings, code, runtime, sample_ids)
            reference_file = save_checkpoint(output / "reference_next.pt", reference)
            record_prediction("reference_next_predictions.json", reference_prediction, 1001)
            report = {"schema": "dancemotion.step69.training_phase.v1", "status": "STEP69_FIRST_PHASE_COMPLETE",
                      "phase": phase, "runtime": runtime, "model_spec": MODEL_SPEC, "config": FIXED_CONFIG,
                      "input_bindings": bindings, "implementation_sha256": code,
                      "trajectory_updates": 1000, "extra_reference_updates": 1, "actual_optimizer_updates": 1001,
                      "first_update_checks": first_update_checks, "reference_update": reference_info,
                      "initial_fit_metrics": pixel_metrics(initial_prediction, data["targets_xy"], source_width),
                      "midpoint_fit_metrics": pixel_metrics(midpoint_prediction, data["targets_xy"], source_width),
                      "checkpoints": [midpoint_file, reference_file], "fit_seconds_including_checks": fit_seconds,
                      "training_images_per_second_including_checks": 1000 * len(sample_ids) / fit_seconds,
                      "same_fit_images_used_for_all_metrics": True}
        else:
            midpoint = load_checkpoint(output / "midpoint.pt", bindings=bindings, code=code, sample_ids=sample_ids, step=1000)
            reference = load_checkpoint(output / "reference_next.pt", bindings=bindings, code=code, sample_ids=sample_ids, step=1001)
            compare_environment(midpoint["runtime"], runtime)
            compare_environment(reference["runtime"], runtime)
            model.load_state_dict(midpoint["model_state"], strict=True)
            optimizer.load_state_dict(midpoint["optimizer_state"])
            restore_rng(midpoint["rng_state"], device)
            loaded_prediction = predict_normalized(model, images)
            loaded_checks = {"model": compare_tree(midpoint["model_state"], model.state_dict()),
                             "optimizer": compare_tree(midpoint["optimizer_state"], optimizer.state_dict()),
                             "prediction": compare_tree(midpoint["prediction_normalized"], loaded_prediction),
                             "rng": compare_tree(midpoint["rng_state"], rng_state(device))}
            log_step(1000, None, loaded_prediction)
            sync(device)
            fit_start = time.perf_counter()
            resumed_info = update(model, optimizer, images, targets)
            resumed_prediction = predict_normalized(model, images)
            resumed_checks = {"model": compare_tree(reference["model_state"], model.state_dict()),
                              "optimizer": compare_tree(reference["optimizer_state"], optimizer.state_dict()),
                              "prediction": compare_tree(reference["prediction_normalized"], resumed_prediction),
                              "rng": compare_tree(reference["rng_state"], rng_state(device))}
            resume_check = {"schema": "dancemotion.step69.resume_verification.v1", "status": "STEP69_CHECKPOINT_RESUME_VERIFIED",
                            "input_bindings": bindings, "implementation_sha256": code,
                            "midpoint_sha256": sha256(output / "midpoint.pt"),
                            "reference_next_sha256": sha256(output / "reference_next.pt"),
                            "saved_update": 1000, "repeated_update": 1001,
                            "checkpoint_producer_pid": midpoint["runtime"]["pid"], "resume_process_pid": os.getpid(),
                            "environment_match": True, "loaded_state": loaded_checks, "next_update": resumed_checks,
                            "numerical_scope": "Same bound inputs, implementation, software and device; no cross-platform reproducibility claim."}
            write_json(output / "resume_check.json", resume_check)
            print("STEP69_CHECKPOINT_RESUME_VERIFIED", flush=True)
            log_step(1001, resumed_info, resumed_prediction)
            # Retain the actual reference files, but release their CPU copies.
            del midpoint, reference
            for step in range(1002, FIXED_CONFIG["steps"] + 1):
                info = update(model, optimizer, images, targets)
                if step % 100 == 0:
                    log_step(step, info, predict_normalized(model, images))
            sync(device)
            fit_seconds = time.perf_counter() - fit_start
            final_prediction = predict_normalized(model, images)
            final = checkpoint_record(model, optimizer, device, final_prediction, 2000, bindings, code, runtime, sample_ids)
            final_file = save_checkpoint(output / "final.pt", final)
            record_prediction("predictions.json", final_prediction, 2000)
            report = {"schema": "dancemotion.step69.training_phase.v1", "status": "STEP69_RESUMED_PHASE_COMPLETE",
                      "phase": phase, "runtime": runtime, "model_spec": MODEL_SPEC, "config": FIXED_CONFIG,
                      "input_bindings": bindings, "implementation_sha256": code,
                      "trajectory_updates": 1000, "extra_reference_updates": 0, "actual_optimizer_updates": 1000,
                      "final_step": 2000, "resume_check_sha256": sha256(output / "resume_check.json"),
                      "final_fit_metrics": pixel_metrics(final_prediction, data["targets_xy"], source_width),
                      "checkpoints": [final_file], "fit_seconds_including_checks": fit_seconds,
                      "training_images_per_second_including_checks": 1000 * len(sample_ids) / fit_seconds,
                      "same_fit_images_used_for_all_metrics": True}

    require(input_bindings(input_root) == bindings, "Training input bytes changed during this phase")
    require(implementation_bindings() == code, "Training implementation changed during this phase")
    sync(device)
    report.update(memory_record(device))
    report["elapsed_seconds_in_worker"] = time.perf_counter() - wall_start
    report["input_and_implementation_bytes_unchanged"] = True
    write_json(report_path, report)
    print(report["status"], flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--phase", required=True, choices=("first", "resume"))
    parser.add_argument("--device", required=True, choices=("cpu", "cuda:0"))
    args = parser.parse_args()
    try:
        run_phase(args.input.resolve(), args.output.resolve(), args.phase, args.device)
    except BaseException as exc:
        failure = {"schema": "dancemotion.step69.training_failure.v1", "phase": args.phase,
                   "pid": os.getpid(), "exception_type": type(exc).__name__, "message": str(exc),
                   "traceback": traceback.format_exc(), "success": False}
        path = args.output / f"{args.phase}_failure.json"
        try:
            if args.output.is_dir() and not path.exists():
                write_json(path, failure)
        except Exception as save_error:
            print(f"STEP69_FAILURE_RECORD_UNAVAILABLE {type(save_error).__name__}: {save_error}", file=sys.stderr, flush=True)
        raise


if __name__ == "__main__":
    main()
