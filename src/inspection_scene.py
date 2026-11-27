"""Bake a disposable, native Blender inspection scene from canonical samples.

Run with Blender --python-exit-code 1 --python src/inspection_scene.py -- ...
No rendering, ray queries, training, add-ons, handlers or embedded Python are used.
The original JSON is authoritative. The .blend is a derived visual inspection
export, NOT a new simulation state or a source of training labels.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from kinematics import make_dancer
from scene_contract import finite_vector, require_name, select_frames
from surface_geometry import body_capsules, evaluate_surface

SCHEMA = "dancemotion.inspection_scene.v1"
INSPECTOR = "inspection_camera"
GEOMETRY_TOLERANCE_M = 1e-6


def plan_scene(clip: dict) -> dict:
    """Plan only existing, explicit samples; never invent a motion or actor ID."""
    frames = select_frames(clip)
    ids = sorted({p["id"] for f in frames for p in f["people"]})
    if any(f"shoe_{pid}" == INSPECTOR for pid in ids):
        raise ValueError("Actor ID conflicts with the inspection camera name")
    camera_names = ["front", "diagonal", "feet", *(f"shoe_{pid}" for pid in ids)]
    if "stage" in clip:
        from box_stage import validate_stage
        stage = validate_stage(clip["stage"])
        camera_names = [c["id"] for c in stage["capture_rig"]["cameras"]]
    else:
        # The legacy orthographic fixture is authored hard-floor kinematics.
        # Stage sources are validated by their declared origin in analyze_clip.
        rig = make_dancer()
        capsules = body_capsules(rig)
        for frame in frames:
            for person in frame["people"]:
                pose_state(rig, capsules, person)
    return {
        "ids": ids, "frames": [f["frame"] for f in frames], "fps": clip["fps"],
        "person_states": sum(len(f["people"]) for f in frames),
        "camera_names": camera_names,
        "presence": {pid: [f["frame"] for f in frames
                           if any(p["id"] == pid for p in f["people"])] for pid in ids},
    }


def evaluate_pose(rig, capsules, person):
    """Measure the canonical state without repairing or imposing motion intent."""
    positions, orientations = rig.forward(person["local_rotations"], person["root_position"])
    return positions, evaluate_surface(positions, orientations, capsules)


def pose_state(rig, capsules, person):
    """Validate an authored hard-floor pose (the legacy orthographic fixture).

    The bake and readback use the same pure evaluator after source validation.
    A recorded body may penetrate a soft contact surface; its source contract is
    fidelity to the recording, not this authored-fixture hard-ground assertion.
    """
    positions, surface = evaluate_pose(rig, capsules, person)
    if surface["minimum_clearance"] < -1e-7:
        raise ValueError(f"Ground penetration: {person['id']}")
    return positions, surface


def validate_reference(reference: dict, source_sha: str, plan: dict) -> dict:
    """The optional camera reference must belong to this exact canonical clip."""
    if reference.get("schema") != "dancemotion.observation.v2":
        raise ValueError("Expected the existing observation.v2 reference")
    if reference.get("source_sha256") != source_sha:
        raise ValueError("Reference observations belong to a different source file")
    cameras = reference.get("cameras")
    if not isinstance(cameras, dict) or set(cameras) != set(plan["camera_names"]):
        raise ValueError("Reference camera set does not match the source actors")
    return cameras


def flat_points(points):
    return [float(v) for point in points for v in point]


def signature(cam, size):
    """Native camera signature for exact static-camera/readback comparisons."""
    return {
        "resolution": list(size), "matrix_world": [list(row) for row in cam.matrix_world],
        "type": cam.data.type, "ortho_scale": cam.data.ortho_scale,
        "lens": cam.data.lens, "sensor_fit": cam.data.sensor_fit,
        "sensor_width": cam.data.sensor_width, "sensor_height": cam.data.sensor_height,
        "shift": [cam.data.shift_x, cam.data.shift_y],
        "clip": [cam.data.clip_start, cam.data.clip_end],
    }


def compare_camera_reference(actual, reference):
    worst = 0.0
    if set(actual) != set(reference):
        raise ValueError("Camera set differs from the recorded reference")
    for name, sig in actual.items():
        expected = reference[name]
        matrix = expected.get("matrix_world")
        if not isinstance(matrix, (list, tuple)) or len(matrix) != 4:
            raise ValueError(f"{name}: reference matrix must be 4 x 4")
        for row in matrix:
            finite_vector(row, 4, f"{name}.matrix_world row")
        scale = expected.get("ortho_scale")
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
            raise ValueError(f"{name}: invalid orthographic scale")
        if expected.get("projection") != "orthographic" or sig["type"] != "ORTHO":
            raise ValueError(f"{name}: this reference comparison is orthographic only")
        for key in ("resolution", "sensor_fit", "shift"):
            if sig[key] != expected.get(key):
                raise ValueError(f"{name}: changed {key}")
        if expected.get("pixel_aspect") != [1.0, 1.0] or expected.get("resolution_percentage") != 100:
            raise ValueError(f"{name}: unsupported reference pixel convention")
        error = max(abs(sig["ortho_scale"] - expected["ortho_scale"]),
                    max(abs(a-b) for ra, rb in zip(sig["matrix_world"], expected["matrix_world"])
                        for a, b in zip(ra, rb)))
        if not math.isfinite(error) or error > 1e-6:
            raise ValueError(f"{name}: camera differs from reference by {error}")
        worst = max(worst, error)
    return worst


def freeze_transform(obj):
    # Accidental-edit protection, not an authorization/security boundary.
    obj.lock_location = (True,) * 3
    obj.lock_rotation = (True,) * 3
    obj.lock_scale = (True,) * 3
    obj.hide_select = True


def actor_objects(parts):
    return [obj for group in parts.values() for obj in group if obj is not None]


def rebind_actors(bpy, ids, capsules):
    actors = {}
    for pid in ids:
        parts = {}
        for c in capsules:
            prefix = f"{pid}.{c.name}"
            parts[c.name] = (bpy.data.objects[prefix + ".start"],
                            bpy.data.objects[prefix + ".end"] if c.start != c.end else None,
                            bpy.data.objects[prefix + ".body"] if c.start != c.end else None)
        for side in ("left", "right"):
            parts[f"shoe.{side}"] = (bpy.data.objects[f"{pid}.{side}.shoe"], None, None)
        actors[pid] = parts
    return actors


def bake_samples(bpy, built, clip, plan):
    from render_scene import set_actor
    scene, rig, capsules = (built[k] for k in ("scene", "rig", "capsules"))
    actors = built["actors"]
    shoes = {(pid, side): [] for pid in plan["ids"] for side in ("left", "right")}
    bounds_min, bounds_max = [math.inf]*3, [-math.inf]*3
    for ordinal, frame in enumerate(clip["frames"], 1):
        number = frame["frame"]
        scene.frame_set(number)
        present = {p["id"] for p in frame["people"]}
        for pid, parts in actors.items():
            for obj in actor_objects(parts):
                obj.hide_render = obj.hide_viewport = pid not in present
                obj.keyframe_insert(data_path="hide_render", frame=number)
                obj.keyframe_insert(data_path="hide_viewport", frame=number)
        for person in frame["people"]:
            pid = person["id"]
            positions, surface = evaluate_pose(rig, capsules, person)
            set_actor(actors[pid], positions, surface, capsules)
            for key, group in actors[pid].items():
                if key.startswith("shoe."):
                    continue
                for obj in (x for x in group if x is not None):
                    obj.keyframe_insert(data_path="location", frame=number)
                    obj.keyframe_insert(data_path="scale", frame=number)
                    rotation = ("rotation_quaternion" if obj.rotation_mode == "QUATERNION"
                                else "rotation_euler")
                    obj.keyframe_insert(data_path=rotation, frame=number)
            for side, mesh in surface["shoes"].items():
                shoes[(pid, side)].append((number, [tuple(v) for v in mesh["vertices"]]))
            for point in positions.values():
                for axis in range(3):
                    bounds_min[axis] = min(bounds_min[axis], point[axis] - 0.15)
                    bounds_max[axis] = max(bounds_max[axis], point[axis] + 0.15)
        if ordinal == 1 or ordinal % 12 == 0 or ordinal == len(clip["frames"]):
            print(f"INSPECTION_BAKE {ordinal}/{len(clip['frames'])} source_frame={number}", flush=True)
    # The capture renderer normally rebuilds shoe meshes per frame. Bake those
    # exact sampled vertices only AFTER its last update, using native absolute
    # shape keys. No extra shoe deformation formula, driver or callback exists.
    for (pid, side), samples in shoes.items():
        obj = actors[pid][f"shoe.{side}"][0]
        if not samples:
            raise ValueError(f"Actor has no sampled shoe state: {pid}")
        obj.data.vertices.foreach_set("co", flat_points(samples[0][1]))
        obj.data.update()
        keys_and_times = []
        for number, vertices in samples:
            shape = obj.shape_key_add(name=f"sample_{number:06d}", from_mix=False)
            obj.data.shape_keys.use_relative = False
            shape.interpolation = "KEY_LINEAR"
            shape.data.foreach_set("co", flat_points(vertices))
            keys_and_times.append((number, float(shape.frame)))
        times = [value for _, value in keys_and_times]
        if any(b <= a for a, b in zip(times, times[1:])):
            raise RuntimeError("Blender did not assign increasing absolute shape-key times")
        keys = obj.data.shape_keys
        for number, value in keys_and_times:
            keys.eval_time = value
            keys.keyframe_insert(data_path="eval_time", frame=number)
    return bounds_min, bounds_max


def add_inspector(bpy, built, bounds):
    from mathutils import Vector
    lo, hi = bounds
    target = Vector([(a+b)/2 for a, b in zip(lo, hi)])
    radius = max(0.5, math.dist(lo, hi)/2)
    bpy.ops.object.camera_add()
    cam = bpy.context.object
    cam.name = INSPECTOR
    cam.data.type = "PERSP"
    cam.data.lens = 35.0
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.sensor_width = 36.0
    size = (1100, 750)
    half_angle = math.atan(36.0 * (size[1]/size[0]) / (2 * cam.data.lens))
    distance = 1.15 * radius / math.sin(half_angle)
    cam.location = target + Vector((1.0, -1.0, 0.65)).normalized() * distance
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam.data.clip_start = 0.05
    cam.data.clip_end = max(100.0, distance + 4*radius)
    if built.get("stage") is not None:
        # A closed room needs an explicit interior inspection start, not a
        # truth-fitted exterior camera looking through an opaque wall.
        initial = built["stage"]["inspection_start"]
        cam.location = initial["location_m"]
        target = Vector(initial["target_m"])
        distance = (target - cam.location).length
        cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
        cam.data.lens = initial["lens_mm"]
        size = tuple(built["stage"]["capture_rig"]["resolution"])
    cam["purpose"] = "inspection_only_not_a_capture_camera"
    scene = built["scene"]
    scene.camera = cam
    scene.render.resolution_x, scene.render.resolution_y = size
    scene.tool_settings.use_keyframe_insert_auto = False
    scene.render.use_lock_interface = True
    for other in scene.objects:
        if other != cam:
            freeze_transform(other)
    bpy.ops.object.select_all(action="DESELECT")
    cam.select_set(True)
    bpy.context.view_layer.objects.active = cam
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                space = area.spaces.active
                space.shading.color_type = "MATERIAL"
                space.overlay.show_extras = False
                space.lock_camera = True
                space.region_3d.view_perspective = "CAMERA"
                space.region_3d.view_camera_zoom = 0
                space.region_3d.view_location = target
                space.region_3d.view_distance = distance
    return cam



def _viewport_mode(mode):
    if mode not in ("solid", "rendered"):
        raise ValueError("Viewport shading must be solid or rendered")
    return mode.upper()


def _viewport_rows(bpy):
    """Observe active 3D spaces in saved screens; no viewport or scene edits."""
    rows = []
    for screen in bpy.data.screens:
        for index, area in enumerate(screen.areas):
            if area.type == "VIEW_3D":
                shading = area.spaces.active.shading
                rows.append({
                    "screen": getattr(screen, "name", "<unnamed>"),
                    "area_index": index,
                    "loaded_mode": shading.type,
                    "scene_lights": bool(shading.use_scene_lights_render),
                    "scene_world": bool(shading.use_scene_world_render),
                    "render_pass": shading.render_pass,
                })
    if not rows:
        raise RuntimeError("No 3D viewport available for inspection")
    return rows


def apply_viewport_mode(bpy, mode):
    """Apply a live-session mode explicitly; never change the stored preference."""
    wanted = _viewport_mode(mode)
    _viewport_rows(bpy)  # Require an actual view before making any change.
    count = 0
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                shading = area.spaces.active.shading
                shading.type = wanted
                shading.use_scene_lights_render = True
                shading.use_scene_world_render = True
                shading.render_pass = "COMBINED"
                count += 1
    return count


def configure_viewports(bpy, mode):
    """Record the requested mode and apply it in the current export session.

    Blender 5.0.1 intentionally loads a saved RENDERED viewport as SOLID.
    The preference survives; activation after load is an explicit viewer action.
    No handler, embedded executable text, or automatic load callback is installed.
    """
    count = apply_viewport_mode(bpy, mode)
    bpy.context.scene["inspection_viewport_shading"] = _viewport_mode(mode)
    return count


def verify_viewports(bpy, mode):
    """Strict LIVE-session check. This is not a .blend round-trip assertion."""
    wanted = _viewport_mode(mode)
    if bpy.context.scene.get("inspection_viewport_shading") != wanted:
        raise RuntimeError("Viewport preference differs from the request")
    rows = _viewport_rows(bpy)
    for row in rows:
        if (row["loaded_mode"] != wanted or not row["scene_lights"]
                or not row["scene_world"] or row["render_pass"] != "COMBINED"):
            raise RuntimeError(f"Live viewport does not match {wanted}: {row}")
    return {"requested_mode": wanted, "live_viewports_checked": len(rows),
            "scene_lights_and_world_enabled_for_rendered_mode": True,
            "verification": "live RNA settings only; not GUI throughput or visual acceptance"}


def verify_saved_viewport_preference(bpy, mode):
    """Check persisted intent and lighting flags; report, do not repair, live mode.

    A saved preference is configuration data. An active rendered viewport is a
    runtime effect. Blender's file loader deliberately separates these two states.
    Geometry verification must not depend on forcing that effect in a batch job.
    """
    wanted = _viewport_mode(mode)
    if bpy.context.scene.get("inspection_viewport_shading") != wanted:
        raise RuntimeError("Saved viewport preference differs from the request")
    rows = _viewport_rows(bpy)
    for row in rows:
        if (not row["scene_lights"] or not row["scene_world"]
                or row["render_pass"] != "COMBINED"):
            raise RuntimeError(f"Saved scene-lighting controls changed: {row}")
    return {"requested_mode": wanted, "saved_viewports_checked": len(rows),
            "loaded_viewports": rows, "live_mode_verified": False,
            "activation": "explicit src/view_inspection.py after loading the file",
            "verification": "persisted preference and lighting controls, not runtime shading",
            "loader_behavior": "Blender 5.0.1 resets RENDERED to SOLID when reading a file"}


def file_sha256(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def read_saved_inspection_metadata(scene, plan, source_relative, source_sha, is_stage):
    """Validate provenance, clock and captured signatures without constructing objects.

    Stored signatures provide exact round-trip/static-camera checks. They are not
    an independent calibration: verify_stage_loaded checks room cameras against
    the canonical source, or recovery requires a separate orthographic reference.
    """
    if (scene.get("dancemotion_inspection_schema") != SCHEMA
            or scene.get("source_manifest") != source_relative
            or scene.get("source_sha256") != source_sha):
        raise RuntimeError("Saved scene provenance differs from the canonical source")
    try:
        frames = json.loads(scene["sample_frames_json"])
        fixed = json.loads(scene["capture_cameras_json"])
    except (KeyError, TypeError, ValueError) as error:
        raise RuntimeError("Saved inspection metadata is missing or malformed") from error
    if frames != plan["frames"] or any(type(f) is not int for f in frames):
        raise RuntimeError("Saved source sample numbers differ")
    if (scene.render.fps != plan["fps"] or scene.render.fps_base != 1.0
            or scene.frame_start != plan["frames"][0]
            or scene.frame_end != plan["frames"][-1]):
        raise RuntimeError("Saved animation clock or frame range differs")
    if not isinstance(fixed, dict) or set(fixed) != set(plan["camera_names"]):
        raise RuntimeError("Saved capture camera set differs")
    keys = {"resolution", "matrix_world", "type", "ortho_scale", "lens",
            "sensor_fit", "sensor_width", "sensor_height", "shift", "clip"}
    for name, value in fixed.items():
        if not isinstance(value, dict) or set(value) != keys:
            raise RuntimeError(f"Malformed saved camera signature: {name}")
        if value["type"] != ("PERSP" if is_stage else "ORTHO"):
            raise RuntimeError(f"Saved camera projection type differs: {name}")
        if value["sensor_fit"] != "HORIZONTAL":
            raise RuntimeError(f"Unsupported saved camera sensor fit: {name}")
        resolution = value["resolution"]
        if (not isinstance(resolution, list) or len(resolution) != 2
                or any(type(n) is not int or n <= 0 for n in resolution)):
            raise RuntimeError(f"Invalid saved camera resolution: {name}")
        matrix = value["matrix_world"]
        if not isinstance(matrix, list) or len(matrix) != 4:
            raise RuntimeError(f"Invalid saved camera matrix: {name}")
        for row in matrix:
            finite_vector(row, 4, f"{name}.matrix_world")
        finite_vector(value["shift"], 2, f"{name}.shift")
        finite_vector(value["clip"], 2, f"{name}.clip")
        for key in ("ortho_scale", "lens", "sensor_width", "sensor_height"):
            v = value[key]
            if type(v) not in (int, float) or not math.isfinite(v) or v <= 0:
                raise RuntimeError(f"Invalid saved camera {key}: {name}")
        if not 0 < value["clip"][0] < value["clip"][1]:
            raise RuntimeError(f"Invalid saved clipping interval: {name}")
    return fixed


def existing_scene_path(root, argument):
    """Recovery accepts only an ordinary, existing .blend under project/scenes."""
    path = argument.expanduser()
    if not path.is_absolute():
        path = root / path
    # Reject lexical parent traversal and symlinks before resolving them away.
    if ".." in path.parts:
        raise ValueError("Parent traversal is not allowed in --verify-existing")
    try:
        relative = path.relative_to(root)
    except ValueError as error:
        raise ValueError("Existing scene must be inside this project") from error
    if not relative.parts or relative.parts[0] != "scenes" or path.suffix != ".blend":
        raise ValueError("Existing scene must be a .blend under project/scenes")
    for component in (path, *path.parents):
        if component == root:
            break
        if component.is_symlink():
            raise ValueError(f"Refusing symlink scene path: {component}")
    if not path.is_file():
        raise ValueError(f"Existing scene not found: {path}")
    return path


def verify_loaded(bpy, clip, plan, expected_cameras, source_sha):
    """Evaluate the reopened .blend. Never call set_actor during this check."""
    from render_scene import audit_actor
    scene = bpy.context.scene
    if scene.get("dancemotion_inspection_schema") != SCHEMA or scene.get("source_sha256") != source_sha:
        raise RuntimeError("Reopened file has incorrect inspection provenance")
    rig = make_dancer()
    capsules = body_capsules(rig)
    actors = rebind_actors(bpy, plan["ids"], capsules)
    cameras = {name: (bpy.data.objects[name], spec["resolution"])
               for name, spec in expected_cameras.items()}
    inspector = bpy.data.objects[INSPECTOR]
    if scene.camera != inspector:
        raise RuntimeError("Inspection camera is not the active camera")
    if set(o.name for o in scene.objects if o.type == "CAMERA") != set(cameras) | {INSPECTOR}:
        raise RuntimeError("Unexpected camera set in inspection export")
    if any(inspector.data == c.data for c, _ in cameras.values()):
        raise RuntimeError("Inspection camera shares a sensor data block")
    for obj, _ in cameras.values():
        if obj.animation_data or obj.data.animation_data or obj.parent or obj.constraints:
            raise RuntimeError("A fixed camera has animation, constraints or a parent")
    summary = {"shoe_vertices_checked": 0, "body_primitives_checked": 0,
               "max_shoe_vertex_error_m": 0.0, "max_body_transform_error_m": 0.0,
               "max_shoe_clearance_error_m": 0.0}
    camera_checks = visibility_checks = 0
    for ordinal, frame in enumerate(clip["frames"], 1):
        scene.frame_set(frame["frame"])
        bpy.context.view_layer.update()
        for name, (obj, size) in cameras.items():
            if signature(obj, size) != expected_cameras[name]:
                raise RuntimeError(f"Fixed camera changed at {frame['frame']}: {name}")
            camera_checks += 1
        present = {p["id"] for p in frame["people"]}
        for pid, parts in actors.items():
            for obj in actor_objects(parts):
                if obj.hide_render != (pid not in present) or obj.hide_viewport != (pid not in present):
                    raise RuntimeError(f"Incorrect presence of {pid} at {frame['frame']}")
                visibility_checks += 1
        depsgraph = bpy.context.evaluated_depsgraph_get()
        for person in frame["people"]:
            positions, surface = evaluate_pose(rig, capsules, person)
            try:
                values = audit_actor(actors[person["id"]], positions, surface, capsules, depsgraph)
            except RuntimeError as error:
                raise RuntimeError(f"Readback frame={frame['frame']} person={person['id']}: {error}") from error
            for key, value in values.items():
                summary[key] = max(summary[key], value) if key.startswith("max_") else summary[key]+value
        if ordinal == 1 or ordinal % 12 == 0 or ordinal == len(clip["frames"]):
            print(f"INSPECTION_READBACK_CHECK {ordinal}/{len(clip['frames'])}", flush=True)
    # Exercise the actual independent camera object at a sampled time. Moving it
    # must not transform any body primitive or fixed camera. No images are made.
    scene.frame_set(plan["frames"][len(plan["frames"])//2])
    bpy.context.view_layer.update()
    before = {o.name: [list(r) for r in o.matrix_world] for o in scene.objects if o != inspector}
    original = inspector.matrix_world.copy()
    inspector.location.x += 1.0
    inspector.location.z += 0.5
    inspector.rotation_euler.z += 0.25
    bpy.context.view_layer.update()
    if inspector.matrix_world == original:
        raise RuntimeError("Inspection camera could not be moved")
    after = {o.name: [list(r) for r in o.matrix_world] for o in scene.objects if o != inspector}
    if before != after:
        raise RuntimeError("Moving the inspector changed another scene object")
    inspector.matrix_world = original
    scene.frame_set(plan["frames"][0])
    bpy.context.view_layer.update()
    return {"geometry_audit": summary, "fixed_camera_sample_checks": camera_checks,
            "object_presence_checks": visibility_checks,
            "inspection_move_other_object_transforms_unchanged": True,
            "sample_geometry_tolerance_m": GEOMETRY_TOLERANCE_M,
            "verified_after_native_file_reopen": True}


README = """DANCEMOTION — INSPECTION ONLY

This is a disposable native-animation export of the canonical JSON source.
No model was trained. No new capture dataset was produced.
Blender 5.0.1 resets Rendered shading to Solid on file load. The requested mode is
stored as inspection_viewport_shading, not a promise that Rendered auto-starts.
Use the explicit external src/view_inspection.py launcher after opening a file,
or manually select the desired shading. No automatic load handler is installed.

The extra inspection_camera is active and has its own perspective lens.
The original capture and diagnostic cameras retain their recorded transforms.
Other objects are selection/transform locked against accidental edits.
Those UI locks are not a security boundary.

Move the mouse over the 3D view. Space plays/pauses; drag the timeline to scrub.
In camera view, Camera to View is enabled: middle-mouse orbit,
Shift+middle-mouse pan, and normal zoom navigation move the inspector.
Numpad 0 toggles camera view. View > Navigation > Walk Navigation is available.
Auto Keying is disabled: moving the inspector does not record a camera track.

Body transforms and shoe absolute shape keys are native baked samples.
No add-ons, embedded executable scripts, drivers, or frame-change callbacks
are needed. Each source sample is checked after the .blend is reopened.
In-between interpolation is a preview, not new canonical motion evidence.

Do not use this file as the capture source. Make scene changes in the canonical
project; rebuild disposable previews. Saving this .blend does not edit source
JSON, existing PNGs, reports, or previous calibration exports.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--reference-observations", type=Path,
                        help="Existing observation.v2 file for camera comparison; never modified")
    parser.add_argument("--output-name", default="inspection_step30")
    parser.add_argument("--viewport-shading", choices=('solid','rendered'), default='solid',
                        help="Requested inspection mode; activate after load with src/view_inspection.py")
    parser.add_argument("--verify-existing", type=Path,
                        help="Recheck a saved project/scenes .blend without baking or saving it")
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else [])
    import bpy
    from render_scene import build_scene, owned_path, write_json
    name = require_name(args.output_name, "Output name")
    source = args.source.expanduser().resolve()
    source_relative = str(source.relative_to(ROOT))
    raw = source.read_bytes()
    source_sha = hashlib.sha256(raw).hexdigest()
    clip = json.loads(raw)
    plan = plan_scene(clip)
    stage_analysis = None
    if "stage" in clip:
        from box_stage import analyze_clip
        stage_analysis = analyze_clip(clip)
        if args.reference_observations:
            raise ValueError("Box-stage export cannot use an old orthographic reference observation file")
    reference = None
    reference_sha = None
    if args.reference_observations:
        reference_path = args.reference_observations.expanduser().resolve()
        reference_path.relative_to(ROOT)
        reference_bytes = reference_path.read_bytes()
        reference_sha = hashlib.sha256(reference_bytes).hexdigest()
        reference = validate_reference(json.loads(reference_bytes), source_sha, plan)
        del reference_bytes
    report = owned_path(Path("data") / f"{name}_report.json")
    if report.exists():
        raise ValueError(f"Refusing to overwrite {report}; choose another --output-name")
    started = time.perf_counter()
    if args.verify_existing:
        if stage_analysis is None and reference is None:
            raise ValueError("Existing orthographic scenes require --reference-observations")
        output = existing_scene_path(ROOT, args.verify_existing)
        before_sha = file_sha256(output)
        print("INSPECTION_VERIFY_EXISTING_NO_BAKE", flush=True)
        bpy.ops.wm.open_mainfile(filepath=str(output), load_ui=True, use_scripts=False)
        fixed = read_saved_inspection_metadata(
            bpy.context.scene, plan, source_relative, source_sha, stage_analysis is not None)
        camera_error = compare_camera_reference(fixed, reference) if reference is not None else None
    else:
        output = owned_path(Path("scenes") / f"{name}.blend")
        if output.exists():
            raise ValueError(f"Refusing to overwrite {output}; choose another --output-name")
        built = build_scene(clip)
        bpy.context.view_layer.update()
        fixed = {key: signature(cam, size) for key, (cam, size) in built["cameras"].items()}
        camera_error = compare_camera_reference(fixed, reference) if reference is not None else None
        bounds = bake_samples(bpy, built, clip, plan)
        add_inspector(bpy, built, bounds)
        configure_viewports(bpy, args.viewport_shading)
        scene = built["scene"]
        scene["dancemotion_inspection_schema"] = SCHEMA
        scene["source_manifest"] = source_relative
        scene["source_sha256"] = source_sha
        scene["capture_cameras_json"] = json.dumps(fixed, sort_keys=True, allow_nan=False)
        scene["sample_frames_json"] = json.dumps(plan["frames"])
        notes = bpy.data.texts.new("INSPECTION_README.txt")
        notes.write(README)
        if stage_analysis is not None:
            notes.write("\nBOX ROOM: 16 x 12 x 4 m interior, four fixed perspective cameras.\n"
                        "Source-defined EEVEE lighting; SOLID is a navigation preview.\n"
                        "The inspector starts inside the closed room; outside shows opaque walls.\n"
                        "Change count or choreography in the canonical source, not this export.\n")
        notes.write(f"\nRequested inspection mode: {args.viewport_shading.upper()}.\n"
                    "Blender resets Rendered to Solid on file load. Launch with the explicit viewer.\n")
        if stage_analysis is not None and stage_analysis.get("recorded_sample_match"):
            notes.write("\nRECORDED MOTION: person states and source timestamps are retained.\n"
                        "Timeline uses 100 Hz sample indices; frame 1 to 1201 spans 12 seconds for Step 38.\n"
                        "Small floor penetration and sway are NOT corrected.\n"
                        "This is not a periodic loop; the loop restart is not simulated motion.\n")
            # Frame dropping affects interactive throughput, not keyed states or
            # sample timing. Playback speed is still an operator check.
            scene.sync_mode = "FRAME_DROP"
        scene.frame_set(plan["frames"][0])
        bpy.context.view_layer.update()
        output.parent.mkdir(parents=True, exist_ok=True)
        if source.read_bytes() != raw:
            raise RuntimeError("Source changed during export")
        print("INSPECTION_SAVE_AND_REOPEN", flush=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(output), check_existing=False)
        before_sha = file_sha256(output)
        del built, scene
        bpy.ops.wm.open_mainfile(filepath=str(output), load_ui=True, use_scripts=False)
        recorded = read_saved_inspection_metadata(
            bpy.context.scene, plan, source_relative, source_sha, stage_analysis is not None)
        if recorded != fixed:
            raise RuntimeError("Saved camera signatures changed during export")
    checks = verify_loaded(bpy, clip, plan, fixed, source_sha)
    checks["viewport_preferences"] = verify_saved_viewport_preference(bpy, args.viewport_shading)
    print(f"INSPECTION_VIEWPORT_PREFERENCE_VERIFIED {args.viewport_shading.upper()}", flush=True)
    print("Loaded viewport modes:", [
        r["loaded_mode"] for r in checks["viewport_preferences"]["loaded_viewports"]],
        flush=True)
    if stage_analysis is not None:
        from stage_scene import verify_stage_loaded
        checks["box_stage"] = {"source_analysis": stage_analysis,
                               "native_checks": verify_stage_loaded(bpy, clip)}
        print("BOX_STAGE_NATIVE_VERIFIED", flush=True)
        if stage_analysis.get("recorded_sample_match"):
            from recorded_motion import validate_recorded_clip
            checks["recorded_motion"] = validate_recorded_clip(clip, ROOT)
            print("RECORDED_MOTION_READBACK_SOURCE_VERIFIED", flush=True)
    if source.read_bytes() != raw:
        raise RuntimeError("Source changed during readback")
    after_sha = file_sha256(output)
    if after_sha != before_sha:
        raise RuntimeError("Native file changed during readback; no report published")
    if report.exists():
        raise ValueError(f"Report appeared during verification: {report}")
    result = {
        "verification_run": "existing_native_readback" if args.verify_existing else "export_and_readback",
        "animation_rebuilt": not bool(args.verify_existing),
        "native_file_unchanged_during_readback": True,
        "schema": SCHEMA, "status": "INSPECTION_SCENE_VERIFIED",
        "source_manifest": source_relative, "source_sha256": source_sha,
        "reference_observations_sha256": reference_sha,
        "reference_camera_max_component_error": camera_error,
        "blend_file": str(output.relative_to(ROOT)),
        "blend_sha256": after_sha,
        "source_samples": len(plan["frames"]), "fps": plan["fps"],
        "person_count": len(plan["ids"]), "person_states_checked": plan["person_states"],
        "fixed_camera_count": len(fixed), "fixed_cameras": fixed,
        "inspection_camera": INSPECTOR, "blender_version": bpy.app.version_string,
        **checks, "elapsed_seconds": time.perf_counter()-started,
        "limitations": ["Native sampled playback and geometry checks, not trained-observer evaluation",
                        "No box room or scene-light variation added by this inspection step",
                        "Original fixed cameras remain orthographic test cameras",
                        "Inspection camera is privileged and excluded from sensor annotations",
                        "Between-sample interpolation is a preview, not canonical simulation truth",
                        "GUI navigation, playback smoothness and visual acceptance require operator inspection",
                        "UI locks can be manually overridden; source JSON remains authoritative"],
    }
    if stage_analysis is not None:
        result["limitations"] = [
            "Native room/playback integrity, not a trained observer or a new capture dataset",
            "Source-defined ceiling-light setup; rendered illumination quality is not checked by this native geometry audit",
            "Fixed ideal perspective cameras; no lens distortion, calibration recovery or capture-label export",
            "Source-declared prescribed choreography; no locomotion or biomechanical validity established",
            "Inspection camera is privileged and excluded from sensor annotations",
            "Between-sample interpolation is a preview, not canonical simulation truth",
            "GUI playback smoothness, navigation and scene-light appearance require operator inspection",
            "UI locks can be manually overridden; source JSON remains authoritative"]
    if "recorded_motion" in checks:
        result["limitations"][3] = ("Playback of recorded MuJoCo states; inherited physical-model limitations "
                                     "remain. No new physics or balance qualification")
        result["limitations"].extend(checks["recorded_motion"]["limitations"])
    write_json(report, result)
    print("INSPECTION_SCENE_VERIFIED", flush=True)
    print(f"Samples: {len(plan['frames'])} | People: {len(plan['ids'])} | Fixed cameras: {len(fixed)} + 1 inspector")
    print("Readback geometry:", checks["geometry_audit"])
    print("Scene:", output)
    print("Report:", report)
    print("Open with explicit live viewport activation (from the project root):")
    print(f"blender --disable-autoexec {output.relative_to(ROOT)} --python src/view_inspection.py")
    print("GUI throughput, playback and visual acceptance remain operator checks.")


if __name__ == "__main__":
    main()
