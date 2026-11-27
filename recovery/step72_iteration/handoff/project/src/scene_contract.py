"""Shared scene-v1 timing and active-surface contracts, without Blender.

Frame numbers are one-based sample numbers: sample_index = frame - 1,
time_seconds = sample_index / fps. Sparse rendering retains this clock.
The accepted camera profile remains landscape orthographic, square pixels.
"""

import math
import re

from kinematics import make_dancer
from shoe_geometry import STATIONS
from surface_geometry import body_capsules


SAFE_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*\Z")


def require_name(value, label):
    if not isinstance(value, str) or not SAFE_NAME.fullmatch(value):
        raise ValueError(f"{label} must be a nonempty filename-safe identifier")
    return value


def finite_vector(value, length, label):
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f"{label} must have {length} components")
    if any(isinstance(x, bool) or not isinstance(x, (int, float))
           or not math.isfinite(x) for x in value):
        raise ValueError(f"{label} must contain finite numbers")


def validate_scene(clip):
    """Validate before fitting cameras, mutating Blender, or writing images."""
    if not isinstance(clip, dict) or clip.get("schema") != "dancemotion.scene.v1":
        raise ValueError("Expected dancemotion.scene.v1")
    fps = clip.get("fps")
    if isinstance(fps, bool) or not isinstance(fps, int) or fps <= 0:
        raise ValueError("fps must be a positive integer")
    frames = clip.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError("Scene needs at least one frame")
    joint_names = set(make_dancer().joints)
    last_frame = 0
    any_people = False
    for frame in frames:
        if not isinstance(frame, dict):
            raise ValueError("Each frame must be an object")
        number = frame.get("frame")
        if isinstance(number, bool) or not isinstance(number, int) or number <= last_frame:
            raise ValueError("Frame numbers must be positive, unique, increasing integers")
        last_frame = number
        people = frame.get("people")
        if not isinstance(people, list):
            raise ValueError(f"Frame {number}: people must be a list")
        ids = set()
        for person in people:
            if not isinstance(person, dict):
                raise ValueError(f"Frame {number}: person must be an object")
            pid = require_name(person.get("id"), "Person id")
            if pid in ids:
                raise ValueError(f"Frame {number}: duplicate id {pid}")
            ids.add(pid)
            finite_vector(person.get("root_position"), 3, f"{pid}.root_position")
            rotations = person.get("local_rotations")
            if not isinstance(rotations, dict) or set(rotations) - joint_names:
                raise ValueError(f"{pid}: rotations must reference known joints")
            for joint, quaternion in rotations.items():
                finite_vector(quaternion, 4, f"{pid}.{joint}")
                norm = math.hypot(*quaternion)
                if not math.isfinite(norm) or norm < 1e-12:
                    raise ValueError(f"{pid}.{joint}: invalid quaternion norm")
            if person.get("intent_label") is not None and not isinstance(person["intent_label"], str):
                raise ValueError(f"{pid}: intent_label must be text or null")
        any_people = any_people or bool(people)
    if not any_people:
        raise ValueError("Scene must contain at least one person")


def select_frames(clip, selection=None):
    """Select original frame IDs; never renumber a sparse inspection sample."""
    validate_scene(clip)
    if selection is None:
        return list(clip["frames"])
    if not isinstance(selection, str) or not selection.strip():
        raise ValueError("--frames needs comma-separated frame numbers")
    tokens = selection.split(",")
    if any(not token.strip().isdigit() for token in tokens):
        raise ValueError("--frames needs comma-separated positive integers")
    numbers = [int(token) for token in tokens]
    if numbers != sorted(set(numbers)):
        raise ValueError("--frames must be unique and increasing")
    available = {frame["frame"]: frame for frame in clip["frames"]}
    missing = set(numbers) - set(available)
    if missing:
        raise ValueError(f"Unknown requested frames: {sorted(missing)}")
    return [available[number] for number in numbers]


def surface_specification(rig):
    return {
        "model": "capsules_and_ballet_slipper_mesh.v1",
        "floor_z": 0.0,
        "units": "meters",
        "body_capsules": [
            {"name": c.name, "start": c.start, "end": c.end, "radius": c.radius}
            for c in body_capsules(rig)
        ],
        "shoe_stations": [list(station) for station in STATIONS],
        "shoe_station_fields": [
            "joint", "forward", "half_width", "upper_depth", "lower_depth"
        ],
        "shoe_radial_samples": 12,
    }
