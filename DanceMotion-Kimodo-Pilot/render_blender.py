#!/usr/bin/env python3
"""Render a final SOMA reference scene with calibrated, geometric annotations.

Run with Blender, not the system Python:
  blender --background --factory-startup --python render_blender.py -- --scene PATH

Joint centers are internal landmarks. First-surface ownership is deliberately
recorded separately from framing and is never called anatomical visibility.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import traceback
from pathlib import Path

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector


CLASS_NAMES = {
    0: "outside_camera_domain", 1: "no_intersection", 2: "same_dancer",
    3: "other_dancer", 4: "environment", 5: "unregistered_surface",
}
ENDPOINT_EXCLUSION_M = 1e-6
PROJECTION_TOLERANCE_PX = 0.002
JOINT_TOLERANCE_M = 1e-5


def write_json(path, value):
    path = Path(path)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def material(name, rgba, roughness=0.65):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = tuple(rgba)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = tuple(rgba)
    bsdf.inputs["Roughness"].default_value = roughness
    return mat


def capsule_mesh(name, radius, length, radial_segments=24, hemisphere_segments=8):
    """One closed mesh: two hemispheres and a cylinder, along local Z."""
    vertices = [(0.0, 0.0, -length / 2 - radius)]
    rings = []
    for k in range(1, hemisphere_segments + 1):
        a = -math.pi / 2 + k * math.pi / (2 * hemisphere_segments)
        rings.append((radius * math.cos(a), -length / 2 + radius * math.sin(a)))
    if length > 1e-12:
        rings.append((radius, length / 2))
    for k in range(1, hemisphere_segments):
        a = k * math.pi / (2 * hemisphere_segments)
        rings.append((radius * math.cos(a), length / 2 + radius * math.sin(a)))
    for r, z in rings:
        for i in range(radial_segments):
            a = 2 * math.pi * i / radial_segments
            vertices.append((r * math.cos(a), r * math.sin(a), z))
    top = len(vertices)
    vertices.append((0.0, 0.0, length / 2 + radius))
    faces = []
    for i in range(radial_segments):
        j = (i + 1) % radial_segments
        faces.append((0, 1 + j, 1 + i))
    for ring in range(len(rings) - 1):
        lower = 1 + ring * radial_segments
        upper = lower + radial_segments
        for i in range(radial_segments):
            j = (i + 1) % radial_segments
            faces.append((lower + i, lower + j, upper + j, upper + i))
    last = 1 + (len(rings) - 1) * radial_segments
    for i in range(radial_segments):
        j = (i + 1) % radial_segments
        faces.append((last + i, last + j, top))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    for p in mesh.polygons:
        p.use_smooth = True
    return mesh


def make_geometry(spec, parent, mat, person_id, object_index):
    radius = float(spec["size"][0])
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("Every visualization geometry needs a positive radius")
    kind = spec["type"]
    if kind == "capsule":
        a, b = np.asarray(spec["fromto"], dtype=float).reshape(2, 3)
        delta = b - a
        length = float(np.linalg.norm(delta))
        center = (a + b) / 2
        rotation = (Vector((0, 0, 1)).rotation_difference(Vector(delta)).to_matrix().to_4x4()
                    if length > 1e-12 else Matrix.Identity(4))
    elif kind == "sphere":
        length = 0.0
        center = np.asarray(spec.get("pos", [0, 0, 0]), dtype=float)
        rotation = Matrix.Identity(4)
    else:
        raise ValueError(f"Unsupported reference geometry: {kind}")
    name = f"{person_id}__{spec['name']}"
    mesh = capsule_mesh(name, radius, length)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.parent = parent
    obj.matrix_parent_inverse = Matrix.Identity(4)
    obj.matrix_basis = Matrix.Translation(Vector(center)) @ rotation
    obj.data.materials.append(mat)
    obj["person_id"] = person_id
    obj["annotation_object_index"] = object_index
    return obj


def setup_world(spec, skeleton):
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = int(spec.get("render_samples", 64))
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 3
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 1
    scene.render.resolution_x = int(spec["width"])
    scene.render.resolution_y = int(spec["height"])
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.film_transparent = False
    scene.render.fps = round(float(spec["fps"]))
    scene.render.fps_base = scene.render.fps / float(spec["fps"])
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.exposure = 0
    scene.view_settings.gamma = 1
    world = bpy.data.worlds.new("Reference studio")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.12, 0.15, 0.19, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.6
    extent = float(spec.get("floor_extent_m", 20))
    bpy.ops.mesh.primitive_plane_add(size=2 * extent, location=(0, 0, 0))
    floor = bpy.context.object
    floor.name = "environment_floor"
    floor["person_id"] = "environment"
    floor["annotation_object_index"] = 0
    floor.data.materials.append(material("Floor", (0.56, 0.59, 0.62, 1), 0.8))
    for name, pos, power, size in [
        ("Key", (-5, -4, 12), 1800, 9), ("Fill", (6, 5, 9), 1100, 10)
    ]:
        data = bpy.data.lights.new(name, "AREA")
        data.energy, data.shape, data.size = power, "DISK", size
        obj = bpy.data.objects.new(name, data)
        bpy.context.collection.objects.link(obj)
        obj.location = pos
        obj.rotation_euler = (Vector((0, 0, 0.8)) - obj.location).to_track_quat("-Z", "Y").to_euler()
    joints, object_names = [], [floor.name]
    for actor in spec["instances"]:
        pid = actor["person_id"]
        mat = material(pid, actor.get("color", [0.15, 0.48, 0.72, 1]))
        actor_joints = []
        for name in skeleton["names"]:
            obj = bpy.data.objects.new(f"{pid}__joint__{name}", None)
            bpy.context.collection.objects.link(obj)
            actor_joints.append(obj)
        for geom in skeleton["geometry"]:
            obj = make_geometry(geom, actor_joints[int(geom["body_index"])], mat, pid, len(object_names))
            object_names.append(obj.name)
        joints.append(actor_joints)
    camera_data = bpy.data.cameras.new("Dataset camera")
    camera_data.type = "PERSP"
    camera_data.sensor_fit = "VERTICAL"
    camera_data.sensor_height = 24
    camera_data.lens = 24 / (2 * math.tan(math.radians(float(spec["cameras"]["fov_y_degrees"])) / 2))
    camera_data.clip_start = float(spec["cameras"].get("clip_start", 0.05))
    camera_data.clip_end = float(spec["cameras"].get("clip_end", 200))
    camera = bpy.data.objects.new("Dataset camera", camera_data)
    bpy.context.collection.objects.link(camera)
    scene.camera = camera
    return scene, camera, joints, object_names


def pose_objects(joints, positions, rotations):
    for p, objects in enumerate(joints):
        for j, obj in enumerate(objects):
            m = Matrix(np.asarray(rotations[p, j], dtype=float).tolist()).to_4x4()
            m.translation = Vector(np.asarray(positions[p, j], dtype=float))
            obj.matrix_world = m
    bpy.context.view_layer.update()
    actual = np.asarray([[list(o.matrix_world.translation) for o in actor] for actor in joints])
    error = float(np.linalg.norm(actual - positions, axis=-1).max())
    if error > JOINT_TOLERANCE_M:
        raise ValueError(f"Blender joint-position mismatch: {error:.9g} m")
    return actual, error


def camera_poses(config, t, start_t, duration):
    poses = [(c["id"], c["position"]) for c in config["fixed"]]
    moving = config["moving"]
    a = float(moving["start_angle_rad"]) + (t - start_t) / duration * (
        float(moving["end_angle_rad"]) - float(moving["start_angle_rad"]))
    center, radius = moving["center"], float(moving["radius"])
    poses.append((moving["id"], [center[0] + radius * math.cos(a),
                               center[1] + radius * math.sin(a), moving["z"]]))
    return poses


def calibrate(scene, camera, position, target):
    camera.location = Vector(position)
    camera.rotation_euler = (Vector(target) - camera.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    w, h = scene.render.resolution_x, scene.render.resolution_y
    p = np.asarray(camera.calc_matrix_camera(graph, x=w, y=h, scale_x=1, scale_y=1), dtype=float)
    k = np.asarray([[p[0, 0] * w / 2, 0, (1 - p[0, 2]) * w / 2],
                    [0, p[1, 1] * h / 2, (1 + p[1, 2]) * h / 2], [0, 0, 1]])
    blender_w2c = np.asarray(camera.matrix_world.inverted(), dtype=float)
    cv = np.diag([1, -1, -1, 1]) @ blender_w2c
    return k, cv, graph


def annotate(scene, camera, positions, k, w2c, graph, person_ids):
    width, height = scene.render.resolution_x, scene.render.resolution_y
    camera_points = positions @ w2c[:3, :3].T + w2c[:3, 3]
    depth = camera_points[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = (camera_points @ k.T)[..., :2] / depth[..., None]
    finite = np.isfinite(uv).all(axis=-1)
    in_frame = finite & (depth > 0) & (uv[..., 0] >= 0) & (uv[..., 0] < width) & (uv[..., 1] >= 0) & (uv[..., 1] < height)
    within_clip = (depth >= camera.data.clip_start) & (depth <= camera.data.clip_end)
    max_projection_error = 0.0
    for p, j in np.argwhere(finite & (depth > 1e-8)):
        ndc = world_to_camera_view(scene, camera, Vector(positions[p, j]))
        independent = np.asarray([ndc.x * width, (1 - ndc.y) * height])
        error = float(np.linalg.norm(uv[p, j] - independent))
        max_projection_error = max(max_projection_error, error)
    if max_projection_error > PROJECTION_TOLERANCE_PX:
        raise ValueError(f"Native camera projection mismatch: {max_projection_error:.9g} px")
    shape = depth.shape
    classes = np.zeros(shape, dtype=np.int8)
    owners = np.full(shape, -2, dtype=np.int16)
    hit_objects = np.full(shape, -1, dtype=np.int32)
    hit_distance = np.full(shape, np.nan, dtype=np.float32)
    cam_pos = np.asarray(camera.matrix_world.translation, dtype=float)
    forward = w2c[2, :3]
    id_to_number = {pid: i + 1 for i, pid in enumerate(person_ids)}
    for p, j in np.argwhere(in_frame & within_clip):
        delta = positions[p, j] - cam_pos
        length = float(np.linalg.norm(delta))
        direction = delta / length
        near_distance = float(camera.data.clip_start) / float(np.dot(forward, direction))
        segment_length = length - near_distance - ENDPOINT_EXCLUSION_M
        if segment_length <= 0:
            continue
        origin = cam_pos + direction * near_distance
        hit, location, normal, face_index, obj, matrix = scene.ray_cast(
            graph, Vector(origin), Vector(direction), distance=segment_length)
        if not hit:
            classes[p, j], owners[p, j] = 1, 0
            continue
        owner = obj.get("person_id", "unregistered")
        owners[p, j] = id_to_number.get(owner, -1 if owner == "environment" else -3)
        classes[p, j] = 2 if owner == person_ids[p] else (3 if owner in id_to_number else (4 if owner == "environment" else 5))
        hit_objects[p, j] = int(obj.get("annotation_object_index", -1))
        hit_distance[p, j] = float(np.linalg.norm(np.asarray(location) - origin))
    return {
        "uv_px": uv.astype(np.float32), "depth_m": depth.astype(np.float32),
        "in_frame": in_frame, "within_clip": within_clip,
        "first_surface_class": classes, "first_surface_owner": owners,
        "first_hit_object_index": hit_objects, "ray_hit_distance_m": hit_distance,
        "joint_positions_world": positions.astype(np.float32),
    }, max_projection_error


def render(scene_dir):
    scene_dir = Path(scene_dir).resolve()
    spec = json.loads((scene_dir / "scene.json").read_text())
    skeleton = json.loads((scene_dir / "skeleton.json").read_text())
    with np.load(scene_dir / "motion.npz", allow_pickle=False) as f:
        motion = {key: f[key] for key in f.files}
    positions = motion["joint_positions_world"]
    rotations = motion["global_rot_mats"]
    times = motion["timestamps_s"]
    expected = (len(times), len(spec["instances"]), len(skeleton["names"]), 3)
    if positions.shape != expected or rotations.shape != expected[:-1] + (3, 3):
        raise ValueError(f"Unexpected motion dimensions: {positions.shape}, {rotations.shape}")
    if not np.isfinite(positions).all() or not np.isfinite(rotations).all():
        raise ValueError("Motion contains non-finite values")
    if len(times) < 2 or not np.allclose(np.diff(times), 1 / float(spec["fps"]), atol=1e-8, rtol=1e-6):
        raise ValueError("Motion timestamps must be uniformly spaced at the declared frame rate")
    indices = [int(x) for x in spec["capture_indices"]]
    if len(indices) != len(set(indices)) or indices != sorted(indices) or any(i < 0 or i >= len(times) for i in indices):
        raise ValueError("Capture indices must be unique, sorted, and within the saved motion")
    out = scene_dir / "renders"
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite render output: {out}")
    out.mkdir()
    try:
        scene, camera, joints, object_names = setup_world(spec, skeleton)
        person_ids = [a["person_id"] for a in spec["instances"]]
        cameras = {}
        arrays = {}
        images = []
        max_joint_error = max_projection_error = 0.0
        duration = len(times) / float(spec["fps"])
        for index in indices:
            scene.frame_set(index + 1)
            actual, err = pose_objects(joints, positions[index], rotations[index])
            max_joint_error = max(max_joint_error, err)
            poses = camera_poses(spec["cameras"], float(times[index]), float(times[0]), duration)
            ids = [x[0] for x in poses]
            if len(ids) != len(set(ids)):
                raise ValueError("Duplicate camera IDs")
            for camera_number, (camera_id, position) in enumerate(poses):
                if not camera_id or any(c in camera_id for c in "/\\") or camera_id in (".", ".."):
                    raise ValueError("Camera IDs must be simple path components")
                k, w2c, graph = calibrate(scene, camera, position, spec["cameras"]["target"])
                annotation, err = annotate(scene, camera, actual, k, w2c, graph, person_ids)
                max_projection_error = max(max_projection_error, err)
                arrays.setdefault(camera_id, []).append(annotation)
                record = {
                    "motion_frame_index": index, "blender_frame": index + 1,
                    "timestamp_s": float(times[index]), "K": k.tolist(),
                    "world_to_camera_cv": w2c.tolist(),
                    "camera_to_world_blender": np.asarray(camera.matrix_world).tolist(),
                    "clip_start_m": camera.data.clip_start, "clip_end_m": camera.data.clip_end,
                    "width": spec["width"], "height": spec["height"],
                }
                cameras.setdefault(camera_id, []).append(record)
                image = out / "rgb" / camera_id / f"{index:06d}.png"
                image.parent.mkdir(parents=True, exist_ok=True)
                scene.render.filepath = str(image)
                scene.cycles.seed = 104729 + index * 8191 + camera_number
                bpy.ops.render.render(write_still=True)
                if not image.is_file() or image.stat().st_size == 0:
                    raise RuntimeError(f"Renderer did not write {image}")
                images.append({"camera_id": camera_id, "motion_frame_index": index,
                               "timestamp_s": float(times[index]), "path": str(image.relative_to(out)),
                               "sha256": sha256(image), "size_bytes": image.stat().st_size})
                print(f"DANCEMOTION_RENDER {len(images)}/{len(indices) * len(poses)} {spec['id']} {camera_id} frame={index}", flush=True)
        class_counts = {name: 0 for name in CLASS_NAMES.values()}
        for cid, entries in arrays.items():
            saved = {key: np.stack([a[key] for a in entries]) for key in entries[0]}
            saved["motion_frame_indices"] = np.asarray(indices, dtype=np.int32)
            saved["timestamps_s"] = times[indices]
            np.savez_compressed(out / f"annotations_{cid}.npz", **saved)
            for code, name in CLASS_NAMES.items():
                class_counts[name] += int(np.sum(saved["first_surface_class"] == code))
        write_json(out / "cameras.json", {
            "coordinate_system": "Z-up world; camera CV axes X-right Y-down Z-forward",
            "pixel_convention": "top-left image-edge origin; pixel centers at column+0.5,row+0.5",
            "intrinsics": "Derived from native Blender perspective projection matrix; square pixels",
            "cameras": cameras,
        })
        write_json(out / "annotation_schema.json", {
            "axes": ["capture_sample", "person", "joint"], "person_ids": person_ids,
            "joint_names": skeleton["names"], "first_surface_class": CLASS_NAMES,
            "first_surface_owner": {"-3": "unregistered_surface", "-2": "outside_camera_domain", "-1": "environment", "0": "no_intersection", **{str(i + 1): pid for i, pid in enumerate(person_ids)}},
            "first_hit_object_index": {str(i): name for i, name in enumerate(object_names)},
            "ray_definition": "Camera near-plane intersection to joint center; endpoint excluded",
            "endpoint_exclusion_m": ENDPOINT_EXCLUSION_M,
            "meaning": "Geometric first-surface ownership on the rendered proxy mesh, not anatomical visibility",
            "missing_ray_distance": "NaN when no geometric intersection query result exists",
            "geometry": "Tessellated capsule/sphere visualization proxies; no claim of skinned anatomy",
        })
        report = {
            "status": "complete", "scene_id": spec["id"], "blender_version": bpy.app.version_string,
            "renderer": "Cycles CPU", "denoising": False, "samples": scene.cycles.samples, "image_count": len(images),
            "person_count": len(person_ids), "joint_count": len(skeleton["names"]),
            "capture_sample_count": len(indices), "camera_count": len(cameras),
            "joint_projection_records": len(images) * len(person_ids) * len(skeleton["names"]),
            "native_joint_max_error_m": max_joint_error,
            "native_projection_max_error_px": max_projection_error,
            "projection_tolerance_px": PROJECTION_TOLERANCE_PX,
            "first_surface_counts": class_counts, "images": images,
            "inputs_sha256": {name: sha256(scene_dir / name) for name in ["scene.json", "skeleton.json", "motion.npz"]},
            "source_motion_kind": spec.get("source_motion_kind", "unspecified"),
            "dynamics_executed": False,
        }
        write_json(out / "render_report.json", report)
        print(f"DANCEMOTION_RENDER_COMPLETE {spec['id']} images={len(images)}", flush=True)
        return report
    except Exception as exc:
        write_json(out / "failure.json", {"status": "failed", "scene_id": spec.get("id"),
                   "error": str(exc), "exception": type(exc).__name__, "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True, type=Path)
    options = parser.parse_args(args)
    render(options.scene)
