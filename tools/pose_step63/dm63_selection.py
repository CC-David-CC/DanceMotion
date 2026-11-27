"""Select and describe a bounded atlas of original recorded poses.

The caller supplies all joints after subtracting that sample's root translation.
The coordinate axes remain world aligned: this module does not rotate poses,
retime them, synthesize poses, or infer contact/visibility.  Only original sample
identifiers are selected.  Numeric pose uniqueness is not a diversity claim.

Standard library only; import ``select_pose_atlas`` from this module.
"""

from __future__ import annotations

import math
from collections.abc import Mapping


JOINT_COUNT = 32
MAX_SELECTED_SAMPLES = 6


def _number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite real number")
    try:
        result = float(value)
    except (OverflowError, ValueError) as error:
        raise ValueError(f"{label} must be a finite real number") from error
    if not math.isfinite(result):
        raise ValueError(f"{label} must be a finite real number")
    return result


def _validated(samples: list[dict], count: int) -> tuple[list[dict], tuple[str, ...]]:
    if not isinstance(samples, list) or not samples:
        raise ValueError("samples must be a nonempty list of original samples")
    if isinstance(count, bool) or not isinstance(count, int):
        raise ValueError("count must be an integer")
    if not 1 <= count <= MAX_SELECTED_SAMPLES:
        raise ValueError(f"count must be between 1 and {MAX_SELECTED_SAMPLES}")
    if count > len(samples):
        raise ValueError("count exceeds the number of original samples")
    joint_names = None
    seen_frames: set[int] = set()
    rows = []
    expected_fields = {"source_frame", "time_seconds", "joints_root_relative_m"}
    for ordinal, sample in enumerate(samples):
        if not isinstance(sample, Mapping) or set(sample) != expected_fields:
            raise ValueError(f"sample {ordinal} must have exactly {sorted(expected_fields)}")
        frame = sample["source_frame"]
        if isinstance(frame, bool) or not isinstance(frame, int) or frame <= 0:
            raise ValueError(f"sample {ordinal} source_frame must be a positive integer")
        if frame in seen_frames:
            raise ValueError(f"duplicate source_frame {frame}")
        seen_frames.add(frame)
        timestamp = _number(sample["time_seconds"], f"frame {frame} time_seconds")
        joints = sample["joints_root_relative_m"]
        if not isinstance(joints, Mapping) or len(joints) != JOINT_COUNT:
            raise ValueError(f"frame {frame} must contain exactly {JOINT_COUNT} joints")
        if any(not isinstance(name, str) or not name for name in joints):
            raise ValueError(f"frame {frame} joint names must be nonempty strings")
        names = tuple(sorted(joints))
        if joint_names is None:
            joint_names = names
        elif names != joint_names:
            raise ValueError(f"frame {frame} has inconsistent joint names")
        coordinates = []
        for name in names:
            point = joints[name]
            if not isinstance(point, (list, tuple)) or len(point) != 3:
                raise ValueError(f"frame {frame} joint {name} must have three coordinates")
            coordinates.append(tuple(_number(x, f"frame {frame} joint {name}") for x in point))
        rows.append({"source_frame": frame, "time_seconds": timestamp,
                     "coordinates": tuple(coordinates)})
    rows.sort(key=lambda row: row["source_frame"])
    if any(left["time_seconds"] >= right["time_seconds"]
           for left, right in zip(rows, rows[1:])):
        raise ValueError("timestamps must strictly increase with source_frame")
    assert joint_names is not None
    return rows, joint_names


def _joint_errors(left: dict, right: dict) -> tuple[float, ...]:
    errors = tuple(math.dist(a, b) for a, b in zip(left["coordinates"], right["coordinates"]))
    if not all(math.isfinite(value) for value in errors):
        raise ValueError("pose displacement exceeds finite floating-point range")
    return errors


def _rms(values: tuple[float, ...] | list[float]) -> float:
    # Scale before squaring so a representable RMS does not overflow an
    # intermediate sum of squares.  The metric is RMS per joint, not coordinate.
    scale = max(values)
    if scale == 0:
        return 0.0
    result = scale * math.sqrt(math.fsum((value / scale) ** 2 for value in values) / len(values))
    if not math.isfinite(result):
        raise ValueError("RMS displacement exceeds finite floating-point range")
    return result


def _pose_distance(left: dict, right: dict) -> float:
    return _rms(_joint_errors(left, right))


def _summary(values: list[float]) -> dict:
    ordered = sorted(values)
    result = {"count": len(ordered), "min": None, "mean": None, "rms": None,
              "p50": None, "p90": None, "p95": None, "p99": None, "max": None}
    if not ordered:
        return result
    result.update(min=ordered[0], mean=math.fsum(value / len(ordered) for value in ordered),
                  rms=_rms(ordered), max=ordered[-1])
    for label, fraction in (("p50", 0.50), ("p90", 0.90), ("p95", 0.95), ("p99", 0.99)):
        result[label] = ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]
    return result


def _coverage(rows: list[dict], selected_indices: list[int], joint_names: tuple[str, ...]) -> dict:
    selected = sorted((rows[index] for index in selected_indices), key=lambda row: row["source_frame"])
    nearest_rms: list[float] = []
    per_joint: dict[str, list[float]] = {name: [] for name in joint_names}
    clusters = {row["source_frame"]: {"rms": [], "joint_max": []} for row in selected}
    assignments = []
    worst_pose = None
    worst_joint = None
    for row in rows:
        candidates = []
        for representative in selected:
            errors = _joint_errors(row, representative)
            distance = _rms(errors)
            candidates.append((distance, representative["source_frame"], errors))
        distance, representative_frame, errors = min(candidates, key=lambda item: (item[0], item[1]))
        nearest_rms.append(distance)
        clusters[representative_frame]["rms"].append(distance)
        clusters[representative_frame]["joint_max"].append(max(errors))
        assignment = {"source_frame": row["source_frame"], "time_seconds": row["time_seconds"],
                      "selected_source_frame": representative_frame, "nearest_rms_m": distance,
                      "max_joint_residual_m": max(errors)}
        assignments.append(assignment)
        # Iterating frames and names in ascending order makes equal-error worst
        # examples deterministic without manufacturing a tolerance-based tie.
        if worst_pose is None or distance > worst_pose["nearest_rms_m"]:
            worst_pose = dict(assignment)
        for name, error in zip(joint_names, errors):
            per_joint[name].append(error)
            if worst_joint is None or error > worst_joint["residual_m"]:
                worst_joint = {"source_frame": row["source_frame"],
                               "selected_source_frame": representative_frame,
                               "joint": name, "residual_m": error}
    by_selected = []
    for selected_row in selected:
        frame = selected_row["source_frame"]
        cluster = clusters[frame]
        by_selected.append({"source_frame": frame, "time_seconds": selected_row["time_seconds"],
                            "assigned_source_sample_count": len(cluster["rms"]),
                            "nearest_rms_m": _summary(cluster["rms"]),
                            "max_joint_residual_m": max(cluster["joint_max"], default=None)})
    assert worst_pose is not None and worst_joint is not None
    return {
        "source_sample_count": len(rows),
        "all_source_samples_evaluated": True,
        "assignment_rule": "nearest selected pose by RMS; exact ties use earliest selected source frame",
        "empty_cluster_meaning": "Equal poses can leave a later selected timestamp with no assigned samples.",
        "quantile_rule": "empirical nearest rank: sorted_values[ceil(p*n)-1]",
        "nearest_rms_m": _summary(nearest_rms),
        "max_nearest_rms_m": worst_pose["nearest_rms_m"],
        "max_joint_residual_m": worst_joint["residual_m"],
        "worst_pose": worst_pose,
        "worst_joint": worst_joint,
        "by_selected_frame": by_selected,
        "by_joint": {name: _summary(values) for name, values in per_joint.items()},
        "nearest_representatives": assignments,
    }


def _movement_ranges(rows: list[dict], joint_names: tuple[str, ...]) -> dict:
    ranges = {}
    for index, name in enumerate(joint_names):
        positions = [row["coordinates"][index] for row in rows]
        minimum = [min(point[axis] for point in positions) for axis in range(3)]
        maximum = [max(point[axis] for point in positions) for axis in range(3)]
        span = [high - low for low, high in zip(minimum, maximum)]
        displacement = [math.dist(positions[0], point) for point in positions]
        if not all(math.isfinite(value) for value in span + displacement):
            raise ValueError("movement range exceeds finite floating-point range")
        ranges[name] = {
            "minimum_xyz_m": minimum,
            "maximum_xyz_m": maximum,
            "axis_span_xyz_m": span,
            "max_displacement_from_first_pose_m": max(displacement),
        }
    return ranges


def select_pose_atlas(samples: list[dict], count: int = 6) -> dict:
    """Select at most six original timestamps and measure their pose coverage.

    ``samples`` is a nonempty list of mappings with exactly these keys:
    ``source_frame`` (positive integer), ``time_seconds`` (finite number), and
    ``joints_root_relative_m`` (the same 32 named XYZ joints in every sample).
    Input order is irrelevant.  Timestamps must increase with source-frame ID.

    The first original frame seeds farthest-point selection.  Each subsequent
    choice maximizes its nearest RMS joint distance to the selected set.  Exact
    numerical ties choose the earliest unselected source frame.  Repeated poses
    at distinct source timestamps are valid: they can have zero novelty.

    ``count`` must be an integer from one through six, no greater than the number
    of original samples.  No minimum diversity or coverage threshold is used.
    """
    rows, joint_names = _validated(samples, count)
    selected = [0]
    selected_set = {0}
    nearest = [_pose_distance(row, rows[0]) for row in rows]
    selection_order = [{"selection_index": 0, "source_frame": rows[0]["source_frame"],
                        "time_seconds": rows[0]["time_seconds"],
                        "novelty_rms_to_previous_selection_m": None,
                        "reason": "first original source frame"}]
    while len(selected) < count:
        candidate = max((index for index in range(len(rows)) if index not in selected_set),
                        key=lambda index: (nearest[index], -rows[index]["source_frame"]))
        selection_order.append({"selection_index": len(selected),
                                "source_frame": rows[candidate]["source_frame"],
                                "time_seconds": rows[candidate]["time_seconds"],
                                "novelty_rms_to_previous_selection_m": nearest[candidate],
                                "reason": "maximum nearest RMS to previously selected poses"})
        selected.append(candidate)
        selected_set.add(candidate)
        for index, row in enumerate(rows):
            nearest[index] = min(nearest[index], _pose_distance(row, rows[candidate]))
    return {
        "schema": "dancemotion.step63.pose_atlas_selection.v1",
        "source_sample_count": len(rows),
        "joint_count": len(joint_names),
        "joint_names": list(joint_names),
        "selected_source_frames": sorted(rows[index]["source_frame"] for index in selected),
        "selection_order": selection_order,
        "exact_distinct_pose_count": len({row["coordinates"] for row in rows}),
        "selected_exact_distinct_pose_count": len({rows[index]["coordinates"] for index in selected}),
        "metric": {
            "name": "root_relative_world_aligned_joint_RMS_m",
            "formula": "sqrt(sum_j(||pose[j]-representative[j]||_2^2)/32)",
            "joint_weighting": "equal weight per joint; XYZ displacement has Euclidean length",
            "translation": "caller subtracts each sample's root translation before this function",
            "orientation": "world orientation retained; no rotational alignment",
            "tie_rule": "exact numerical ties choose earliest original source frame",
        },
        "coverage": _coverage(rows, selected, joint_names),
        "movement_ranges": _movement_ranges(rows, joint_names),
        "limitations": [
            "Measures sampled positional coverage within one supplied recording only.",
            "Numeric uniqueness and zero/nonzero novelty do not certify meaningful motion diversity.",
            "Root translation has been removed by the caller; world orientation remains in the metric.",
            "Joint positions do not capture rotations that leave the sampled joint centers unchanged.",
            "No temporal continuity, velocity, acceleration, contact, balance, visibility, or sensor coverage certification.",
            "Greedy farthest-point selection is deterministic; it is not claimed to be an optimal covering set.",
            "The full supplied recording is described; no held-out independence or model generalization is established.",
            "Only original timestamps are selected; there are no new poses or interpolated physical measurements.",
        ],
    }
