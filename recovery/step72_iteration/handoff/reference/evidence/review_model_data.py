"""Actual RGB/data checks and static source review; never imports or mocks Torch."""
from __future__ import annotations

import ast
from collections import defaultdict
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
import statistics
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "work/step69_package"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(PACKAGE))
import dm69_data as data_module


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def metrics_independent(predicted, truth):
    errors = [math.dist(p, t) for image_p, image_t in zip(predicted, truth)
              for p, t in zip(image_p, image_t)]
    ordered = sorted(errors)
    index = .95 * (len(errors) - 1)
    lower = int(math.floor(index))
    upper = int(math.ceil(index))
    p95 = ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)
    return {"joint_observations": len(errors), "mean_error_px": statistics.mean(errors),
            "median_error_px": statistics.median(errors), "p95_error_px": p95,
            "max_error_px": max(errors),
            "mean_squared_euclidean_error_px2": statistics.mean(x * x for x in errors)}


def compare_metrics(actual, expected):
    for key, value in expected.items():
        require(math.isclose(actual[key], value, rel_tol=1e-12, abs_tol=1e-10), f"Metric differs: {key}")


def literal_assignment(tree, name):
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(x, ast.Name) and x.id == name for x in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError("Missing literal assignment " + name)


def main():
    input_root = PACKAGE / "input"
    data = data_module.decode(input_root)
    require("torch" not in sys.modules, "The data path imported Torch")
    images, truth = data["images"], data["targets_xy"]
    rows, names = data["rows"], data["experiment"]["joint_names"]
    require(images.shape == (20, 360, 640, 3) and images.dtype == np.uint8, "Image tensor boundary differs")
    require(truth.shape == (20, 32, 2) and truth.dtype == np.float64, "Target boundary differs")
    source_annotations = {}
    annotation_records = []
    for original, record in data["provenance"]["original_annotations"].items():
        local, returned = input_root / record["path"], ROOT / "work/step67_return" / original
        require(local.read_bytes() == returned.read_bytes(), "Source annotation copy differs from the actual return")
        source_annotations[original] = read(returned)
        annotation_records.append({"original_path": original, "sha256": digest(returned)})
    proof_records = []
    for case, record in data["provenance"]["original_catalog_proofs"].items():
        local, returned = input_root / record["path"], ROOT / "work/step68_return" / record["original_path"]
        require(local.read_bytes() == returned.read_bytes(), "Catalog proof copy differs from actual Step68 return")
        proof_records.append({"case": case, "original_path": record["original_path"], "sha256": digest(returned)})
    native_bytes = 0
    for sensor, row, xy in zip(data["sensors"], rows, truth):
        returned = ROOT / "work/step67_return" / row["original_image_path"]
        local = input_root / sensor["image_path"]
        require(local.read_bytes() == returned.read_bytes(), "Portable RGB differs from actual Step67 PNG")
        native_bytes += returned.stat().st_size
        original = source_annotations[row["annotation_path"]]["images"][row["image_index"]]
        require(original["source_frame"] == row["source_frame"] and original["camera_id"] == row["camera_id"],
                "Original observation binding differs")
        original_xy = np.asarray([original["people"][0]["joints"][j]["pixel_xy"] for j in names], dtype=np.float64)
        require(np.array_equal(original_xy, xy), "Portable targets differ from actual returned annotation")

    image_hashes = [hashlib.sha256(image.tobytes(order="C")).hexdigest() for image in images]
    groups = defaultdict(list)
    for index, value in enumerate(image_hashes):
        groups[value].append(index)
    duplicate_groups = []
    for indices in groups.values():
        if len(indices) > 1:
            duplicate_groups.append({"sample_ids": [rows[i]["sample_id"] for i in indices],
                                     "identical_targets": all(np.array_equal(truth[indices[0]], truth[i]) for i in indices[1:])})
    require(not duplicate_groups, "Processed images collide; inspect whether the frozen fitting goal is possible")

    normalized_float32 = (truth / 1280.0).astype(np.float32)
    quantized_roundtrip = normalized_float32.astype(np.float64) * 1280.0
    quantization_distance = np.linalg.norm(quantized_roundtrip - truth, axis=-1)
    require(float(quantization_distance.max()) < 0.0001, "Coordinate precision consumes the fitting tolerance")
    # The actual source contract has an image-edge origin.  Uniform resizing
    # maps the coordinate by 0.5, including outside-image coordinates.
    edge_control = np.asarray([[-10., -4.], [0., 0.], [.5, .5], [1279.5, 719.5], [1280., 720.], [1300., 800.]])
    require(np.array_equal((edge_control * .5) * 2., edge_control), "Edge coordinate transform failed")
    require(edge_control[0, 0] * .5 < 0 and edge_control[-1, 0] * .5 > 640, "Transform clips off-image coordinates")

    controls = []
    for control_name, predicted in (("identity", truth.copy()), ("translation_3_4_px", truth + [3., 4.])):
        measured = data_module.calculate_metrics(predicted, truth, names, rows)
        independent = metrics_independent(predicted.tolist(), truth.tolist())
        compare_metrics(measured, independent)
        expected_error = 0. if control_name == "identity" else 5.
        require(abs(measured["mean_error_px"] - expected_error) < 1e-12 and measured["joint_observations"] == 640,
                "Complete-joint metric control failed")
        for group in measured["per_joint"] + measured["per_image"]:
            require(abs(group["mean_error_px"] - expected_error) < 1e-12, "Grouped metrics dropped/changed targets")
        controls.append({"name": control_name, "expected_mean_error_px": expected_error,
                         "measured_mean_error_px": measured["mean_error_px"], "joint_observations": 640})
    references = data_module.baselines(data)
    global_pose = [[statistics.mean(truth[:, j, c].tolist()) for c in range(2)] for j in range(32)]
    compare_metrics(references["global_fit_mean_pose"], metrics_independent([global_pose] * 20, truth.tolist()))
    conditional = []
    for row in rows:
        indices = [i for i, r in enumerate(rows) if r["camera_id"] == row["camera_id"]]
        conditional.append([[statistics.mean(truth[indices, j, c].tolist()) for c in range(2)] for j in range(32)])
    compare_metrics(references["supervision_only_per_camera_mean_pose"], metrics_independent(conditional, truth.tolist()))

    fixture = HERE / "invalid_input_fixture"
    require(not fixture.exists(), "Negative-input fixture already exists")
    shutil.copytree(input_root, fixture)
    rejected = []
    for kind in ("sensor_truth_field", "changed_native_joint", "wrong_world_identity"):
        filename = "sensors.json" if kind == "sensor_truth_field" else "targets.json"
        path = fixture / filename
        original_bytes = path.read_bytes()
        altered = json.loads(original_bytes)
        if kind == "sensor_truth_field":
            altered[0]["camera_id"] = "room_NE"
        elif kind == "changed_native_joint":
            altered["rows"][0]["pixel_xy"][0][0] += .25
        else:
            # Preserve the number of world IDs by swapping two whole source
            # samples; a mere cardinality check would miss this corruption.
            first, second = altered["rows"][0]["world_sample_id"], altered["rows"][5]["world_sample_id"]
            for row in altered["rows"]:
                if row["world_sample_id"] == first:
                    row["world_sample_id"] = second
                elif row["world_sample_id"] == second:
                    row["world_sample_id"] = first
        path.write_text(json.dumps(altered, allow_nan=False))
        try:
            data_module.validate(fixture)
        except ValueError as exc:
            rejected.append({"case": kind, "rejection": str(exc)})
        else:
            raise AssertionError("Invalid input accepted: " + kind)
        finally:
            path.write_bytes(original_bytes)
    data_module.validate(fixture)

    source_hashes, trees = {}, {}
    for filename in ("dm69_data.py", "dm69_model.py", "dm69_train.py", "dm69_verify.py"):
        path = PACKAGE / filename
        source = path.read_text()
        trees[filename] = ast.parse(source, filename=str(path))
        compile(source, str(path), "exec")
        source_hashes[filename] = digest(path)
    spec = literal_assignment(trees["dm69_model.py"], "MODEL_SPEC")
    model_class = next(node for node in trees["dm69_model.py"].body if isinstance(node, ast.ClassDef) and node.name == "PoseRegressor")
    forward = next(node for node in model_class.body if isinstance(node, ast.FunctionDef) and node.name == "forward")
    require([arg.arg for arg in forward.args.args] == ["self", "rgb"] and forward.args.kwarg is None
            and forward.args.vararg is None, "Model forward exposes non-image inputs")
    invocations = [node for node in ast.walk(trees["dm69_train.py"]) if isinstance(node, ast.Call)
                   and isinstance(node.func, ast.Name) and node.func.id == "model"]
    require(len(invocations) == 2 and all(len(call.args) == 1 and isinstance(call.args[0], ast.Name)
            and call.args[0].id == "images" and not call.keywords for call in invocations), "A model invocation passes metadata")
    w, h = spec["input_size_wh"]
    input_channels, parameter_count = 3, 0
    dimensions = []
    for output_channels in spec["conv_channels"]:
        parameter_count += input_channels * output_channels * 3 * 3 + output_channels
        w, h = (w + 2 - 3) // 2 + 1, (h + 2 - 3) // 2 + 1
        dimensions.append([output_channels, h, w])
        input_channels = output_channels
    parameter_count += (input_channels * h * w + 1) * spec["hidden_units"]
    parameter_count += (spec["hidden_units"] + 1) * 64
    require(dimensions[-1] == spec["final_feature_shape_chw"] and parameter_count == spec["parameter_count"] == 2026920,
            "Static model shape/parameter derivation differs")
    require("torch" not in sys.modules, "This review unexpectedly executed Torch")

    result = {
        "schema": "dancemotion.step69.model_data_static_review.v1",
        "status": "STATIC_AND_ACTUAL_RGB_DATA_REVIEW_COMPLETE",
        "scope": "Executed actual PNG decoding, actual source/target checks, analytic coordinate/metric controls, and invalid-input rejection. Inspected/compiled Torch source without importing, mocking or executing Torch.",
        "implementation_sha256": source_hashes,
        "input_bindings_sha256": data_module.input_bindings(input_root),
        "actual_png_count": 20, "actual_png_bytes": native_bytes,
        "annotation_copies": annotation_records, "catalog_proof_copies": proof_records,
        "joint_observations": 640, "world_samples": 4, "episodes": 2, "related_source_families": 1,
        "processed_image_sha256": [{"sample_id": row["sample_id"], "rgb_uint8_hwc_sha256": value}
                                   for row, value in zip(rows, image_hashes)],
        "processed_image_duplicate_groups": duplicate_groups,
        "identifiability_scope": "No exact processed-input collisions occur. This does not establish joint visibility, pose identifiability, successful optimization, or generalization.",
        "normalization_roundtrip_max_joint_error_px": float(quantization_distance.max()),
        "normalization_roundtrip_max_coordinate_error_px": float(np.max(np.abs(quantized_roundtrip - truth))),
        "coordinate_contract": "Native image-edge xy; resizing halves both coordinates, model targets divide both native axes by 1280; no half-pixel correction, no clipping.",
        "constructed_metric_controls_only": controls,
        "global_mean_pose_error_px": references["global_fit_mean_pose"]["mean_error_px"],
        "global_mean_pose_max_error_px": references["global_fit_mean_pose"]["max_error_px"],
        "supervision_only_camera_mean_error_px": references["supervision_only_per_camera_mean_pose"]["mean_error_px"],
        "supervision_only_camera_mean_max_error_px": references["supervision_only_per_camera_mean_pose"]["max_error_px"],
        "negative_input_checks": rejected,
        "model_shape_derivation_chw": dimensions,
        "model_parameter_count_static_derivation": parameter_count,
        "model_forward_arguments": ["rgb_tensor"],
        "worker_model_call_count_static": len(invocations),
        "static_checkpoint_review": {
            "two_training_processes": "First1000 updates plus one reference update; fresh process reloads saved model/Adam/RNG and repeats update1001 before continuing to2000.",
            "comparison_atol": 1e-7, "comparison_rtol": 1e-6,
            "gradient_checks": "Each update checks finite loss, every parameter gradient present/finite, and updated parameter finiteness. First update additionally requires nonzero total gradient and changed parameter tensors.",
            "fresh_final_readback": "Strict model and Adam state loading, every optimizer step=2000, saved prediction comparison, reversed image batch and identical blank-image controls; same-data fitting metrics only.",
            "checkpoint_loader": "torch.load(...,map_location='cpu',weights_only=True); frozen config/input/source bindings verified.",
            "fit_outcome": "Mean<=2 native px and max<=8 native px is a declared measured goal; failure to meet it remains a completed diagnostic outcome.",
            "review_finding_resolved": "Final verifier now separately requires the recorded finite nonzero first update before success status.",
        },
        "torch_import_available": importlib.util.find_spec("torch") is not None,
        "torch_execution_performed": False,
        "cuda_execution_performed": False,
        "learned_predictions_created": False,
        "fit_or_recovery_claim": "Pending the user's actual PyTorch/device execution.",
        "primary_api_references": [
            "https://docs.pytorch.org/tutorials/beginner/saving_loading_models",
            "https://docs.pytorch.org/docs/stable/notes/serialization",
            "https://docs.pytorch.org/docs/stable/notes/randomness",
            "https://docs.pytorch.org/docs/2.15/generated/torch.optim.Adam.html",
        ],
    }
    output = HERE / "review.json"
    output.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": result["status"], "report": str(output), "sha256": digest(output),
                      "processed_unique_images": len(groups), "joint_observations": 640,
                      "normalization_floor_px": result["normalization_roundtrip_max_joint_error_px"],
                      "negative_inputs_rejected": len(rejected), "torch_executed": False}, indent=2))


if __name__ == "__main__":
    main()
