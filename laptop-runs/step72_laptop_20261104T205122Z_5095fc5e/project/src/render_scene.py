"""Render canonical scene samples; audit actual evaluated Blender geometry.

Use Blender --python-exit-code 1 --python src/render_scene.py -- [options].
Each sample directly sets the entire body and its shoes from FK. Capture
outputs stay unchanged. inspection_scene.py exports separate native playback.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kinematics import make_dancer
from primitive_transforms import cylinder_transform
from first_surface import SURFACE_RAY_SEMANTICS, make_surface_ray, orthographic_segment
from mesh_rays import MeshRayIndex
from scene_contract import require_name, select_frames, surface_specification
from shoe_geometry import shoe_mesh
from surface_geometry import body_capsules, evaluate_surface


def owned_path(relative):
    path = ROOT / relative
    for component in (path, *path.parents):
        if component == ROOT:
            break
        if component.is_symlink():
            raise ValueError(f"Refusing symlink output: {component}")
    path.resolve().relative_to(ROOT)
    return path


def material(name, rgb):
    result = bpy.data.materials.new(name)
    result.diffuse_color = (*rgb, 1)
    return result


def sphere(name, radius, color):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, radius=1)
    obj = bpy.context.object
    obj.name = name
    obj.scale = (radius,) * 3
    obj.data.materials.append(color)
    return obj


def rod(name, radius, color):
    bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=1, depth=1)
    obj = bpy.context.object
    obj.name = name
    obj.scale = (radius, radius, 1)
    obj.data.materials.append(color)
    return obj


def make_actor(pid, capsules, colors):
    parts = {}
    for capsule in capsules:
        name = capsule.name
        color = (colors["palm"] if name.endswith("palm_pad") else
                 colors["head"] if name == "head_volume" else
                 colors["pelvis"] if name == "pelvis_volume" else colors["body"])
        prefix = f"{pid}.{name}"
        start = sphere(prefix + ".start", capsule.radius, color)
        end = body = None
        if capsule.start != capsule.end:
            end = sphere(prefix + ".end", capsule.radius, color)
            body = rod(prefix + ".body", capsule.radius, color)
        parts[name] = (start, end, body)
    for side in ("left", "right"):
        mesh = bpy.data.meshes.new(f"{pid}.{side}.shoe_mesh")
        obj = bpy.data.objects.new(f"{pid}.{side}.shoe", mesh)
        bpy.context.collection.objects.link(obj)
        mesh.materials.append(colors["shoe"])
        parts[f"shoe.{side}"] = (obj, None, None)
    return parts


def set_actor(parts, positions, surface, capsules):
    for capsule in capsules:
        start, end, body = parts[capsule.name]
        a = positions[capsule.start]
        b = positions[capsule.end]
        start.location = a
        if end is not None:
            end.location = b
            # Keep endpoint arithmetic in canonical precision until assignment.
            # A float32 track-quaternion can lose a small, genuine segment tilt.
            location, rotation, scale = cylinder_transform(a, b, capsule.radius)
            body.location = location
            body.rotation_mode = "QUATERNION"
            body.rotation_quaternion = rotation
            body.scale = scale
    for side, shoe in surface["shoes"].items():
        mesh = parts[f"shoe.{side}"][0].data
        mesh.clear_geometry()
        mesh.from_pydata(shoe["vertices"], [], shoe["faces"])
        mesh.update()


def audit_actor(parts, positions, surface, capsules, depsgraph):
    """Check evaluated transforms and all evaluated shoe vertices.

    Uses https://docs.blender.org/api/5.0/bpy.types.Depsgraph.html .
    Capsule surfaces remain analytic approximations: these checks audit
    centers, radii and segment endpoints of their rendered primitives.
    """
    audit = {"shoe_vertices_checked": 0, "body_primitives_checked": 0,
             "max_shoe_vertex_error_m": 0.0, "max_body_transform_error_m": 0.0,
             "max_shoe_clearance_error_m": 0.0}
    def finite(values, label):
        if not all(math.isfinite(value) for value in values):
            raise RuntimeError(f"Nonfinite evaluated Blender geometry: {label}")

    body_error = 0.0
    worst_body = None
    def body_measure(error, obj, measure, actual, expected):
        nonlocal body_error, worst_body
        if error > body_error:
            body_error = error
            worst_body = {"object": obj.name, "measure": measure,
                          "actual": list(actual), "expected": list(expected)}

    for capsule in capsules:
        start, end, body = parts[capsule.name]
        endpoints = [(start, positions[capsule.start])]
        if end is not None:
            endpoints.append((end, positions[capsule.end]))
        for obj, expected_center in endpoints:
            matrix = obj.evaluated_get(depsgraph).matrix_world
            finite((value for row in matrix for value in row), obj.name)
            finite(matrix.to_scale(), obj.name + " scale")
            body_measure(math.dist(matrix.translation, expected_center), obj,
                         "sphere_center", matrix.translation, expected_center)
            body_measure(max(abs(x-capsule.radius) for x in matrix.to_scale()), obj,
                         "sphere_scale", matrix.to_scale(), (capsule.radius,)*3)
            audit["body_primitives_checked"] += 1
        if body is not None:
            matrix = body.evaluated_get(depsgraph).matrix_world
            finite((value for row in matrix for value in row), body.name)
            finite(matrix.to_scale(), body.name + " scale")
            for z, joint in ((-0.5, capsule.start), (0.5, capsule.end)):
                endpoint = matrix @ Vector((0, 0, z))
                finite(endpoint, body.name + " endpoint")
                body_measure(math.dist(endpoint, positions[joint]), body,
                             "cylinder_endpoint:" + joint, endpoint, positions[joint])
            body_measure(max(abs(matrix.to_scale().x-capsule.radius),
                             abs(matrix.to_scale().y-capsule.radius)), body,
                         "cylinder_radial_scale", tuple(matrix.to_scale())[:2],
                         (capsule.radius, capsule.radius))
            audit["body_primitives_checked"] += 1
    audit["max_body_transform_error_m"] = body_error
    for side, shoe in surface["shoes"].items():
        evaluated = parts[f"shoe.{side}"][0].evaluated_get(depsgraph)
        mesh = evaluated.data
        if len(mesh.vertices) != len(shoe["vertices"]) or len(mesh.polygons) != len(shoe["faces"]):
            raise RuntimeError(f"Evaluated shoe topology count changed: {side}")
        for polygon, expected in zip(mesh.polygons, shoe["faces"]):
            if tuple(polygon.vertices) != tuple(expected):
                raise RuntimeError(f"Evaluated shoe topology changed: {side}")
        minimum_z = math.inf
        for vertex, expected in zip(mesh.vertices, shoe["vertices"]):
            world = evaluated.matrix_world @ vertex.co
            finite(world, side + " shoe vertex")
            error = math.dist(world, expected)
            audit["max_shoe_vertex_error_m"] = max(audit["max_shoe_vertex_error_m"], error)
            minimum_z = min(minimum_z, world.z)
            audit["shoe_vertices_checked"] += 1
        error = abs(minimum_z - surface["clearances"][f"{side}_shoe"])
        audit["max_shoe_clearance_error_m"] = max(audit["max_shoe_clearance_error_m"], error)
    for key, value in audit.items():
        if key.startswith("max_") and (not math.isfinite(value) or value > 1e-6):
            witness = ("; witness=" + json.dumps(worst_body, sort_keys=True)
                       if key == "max_body_transform_error_m" else "")
            raise RuntimeError(f"Blender geometry audit failed: {key}={value} m{witness}")
    return audit


def build_frame_ray_index(actors, present, floor, depsgraph):
    """Index actual evaluated world triangles, excluding absent actors.

Mesh tessellation API: https://docs.blender.org/api/5.0/bpy.types.Mesh.html
The analytic capsules are not substituted for the rendered primitive meshes.
"""
    objects = [(None, floor)]
    for pid in sorted(present):
        for parts in actors[pid].values():
            objects.extend((pid, obj) for obj in parts if obj is not None)
    vertices, polygons, face_owners = [], [], []
    object_owners = {}
    for owner, obj in objects:
        if obj.hide_render or obj.type != "MESH" or obj.name in object_owners:
            raise RuntimeError(f"Invalid active render-mesh registry entry: {obj.name}")
        object_owners[obj.name] = owner
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.data
        mesh.calc_loop_triangles()
        offset = len(vertices)
        world = [tuple(evaluated.matrix_world @ vertex.co) for vertex in mesh.vertices]
        if not world or not all(math.isfinite(x) for vertex in world for x in vertex):
            raise RuntimeError(f"Invalid evaluated ray geometry: {obj.name}")
        vertices.extend(world)
        for triangle in mesh.loop_triangles:
            polygons.append(tuple(offset + index for index in triangle.vertices))
            face_owners.append((owner, obj.name))
    for obj in bpy.context.scene.objects:
        if obj.type == "MESH" and not obj.hide_render and obj.name not in object_owners:
            raise RuntimeError(f"Render-enabled scene mesh is outside the surface-ray registry: {obj.name}")
    if not polygons:
        raise RuntimeError("No evaluated triangles for surface rays")
    return {"index": MeshRayIndex(vertices, polygons, [name for owner, name in face_owners]),
            "vertices": vertices, "polygons": polygons, "face_owners": face_owners,
            "object_owners": object_owners}


def sample_surface_ray(geometry, point, camera_spec, target_owner):
    segment = orthographic_segment(point, camera_spec)
    hit = None
    if segment["classification"] == "query":
        result = geometry["index"].ray_cast(
            segment["origin_world"], segment["direction_world"], segment["max_distance_m"])
        if result is not None:
            position, index, distance = result
            owner, object_name = geometry["face_owners"][index]
            hit = {"owner_id": owner, "object_name": object_name,
                   "triangle_world": [list(geometry["vertices"][i]) for i in geometry["polygons"][index]],
                   "position_world": list(position), "distance_m": distance}
    return make_surface_ray(point, camera_spec, target_owner, hit, geometry["object_owners"])


def camera(name, location, target, scale):
    bpy.ops.object.camera_add(location=location)
    obj = bpy.context.object
    obj.name = name
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()
    obj.data.type = "ORTHO"
    obj.data.ortho_scale = scale
    obj.data.sensor_fit = "HORIZONTAL"
    obj.data.shift_x = obj.data.shift_y = 0.0
    return obj


def make_cameras(clip, rig, ids):
    cameras = {
        "front": (camera("front", (0, 7, 2.4), (0, 0, 1.0), 5.8), (1100, 750)),
        "diagonal": (camera("diagonal", (5, 6, 2.5), (0, 0, 1.0), 6.4), (1100, 750)),
        "feet": (camera("feet", (0, 3.8, 0.7), (0, 0, 0.28), 5.6), (1400, 450)),
    }
    scopes = {
        "front": {"purpose": "scene", "target_ids": ids, "coverage": "body"},
        "diagonal": {"purpose": "scene", "target_ids": ids, "coverage": "body"},
        "feet": {"purpose": "diagnostic", "target_ids": ids, "coverage": "shoes"},
    }
    # Fit the complete original clip even for a sparse render selection.
    # These truth-fitted diagnostic cameras are privileged inspection aids.
    points_by_id = {pid: [] for pid in ids}
    for frame in clip["frames"]:
        for person in frame["people"]:
            positions, orientations = rig.forward(person["local_rotations"], person["root_position"])
            for side in ("left", "right"):
                vertices, _ = shoe_mesh(positions, orientations, side)
                points_by_id[person["id"]].extend(Vector(vertex) for vertex in vertices)
    for pid, points in points_by_id.items():
        lower = Vector([min(p[axis] for p in points) for axis in range(3)])
        upper = Vector([max(p[axis] for p in points) for axis in range(3)])
        points.extend(Vector((x, y, 0)) for x in (lower.x, upper.x) for y in (lower.y, upper.y))
        lower = Vector([min(p[axis] for p in points) for axis in range(3)])
        upper = Vector([max(p[axis] for p in points) for axis in range(3)])
        target = (lower + upper) / 2
        name = f"shoe_{pid}"
        cam = camera(name, target + Vector((6.0, 4.8, 2.7)), target, 1.0)
        width, height = 950, 650
        world_to_view = cam.rotation_euler.to_matrix().transposed()
        local = [world_to_view @ (point - target) for point in points]
        required_width = 2 * max(abs(point.x) for point in local)
        required_height = 2 * max(abs(point.y) for point in local)
        cam.data.ortho_scale = 1.30 * max(required_width, required_height * width / height)
        cameras[name] = (cam, (width, height))
        scopes[name] = {"purpose": "diagnostic", "target_ids": [pid], "coverage": "shoes"}
    return cameras, scopes


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def build_scene(clip):
    """Build the shared canonical scene for capture or a derived inspection export.

    Cameras, geometry, materials and render settings have the same construction
    path. The returned objects are owned by this fresh Blender scene.
    """
    select_frames(clip)  # Validate before deleting any scene objects.
    stage = clip.get("stage")
    if "stage" in clip:
        from box_stage import validate_stage
        validate_stage(stage)
    ids = sorted({person["id"] for frame in clip["frames"] for person in frame["people"]})
    rig = make_dancer()
    capsules = body_capsules(rig)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1
    scene.display.shading.color_type = "MATERIAL"
    scene.render.fps = clip["fps"]
    scene.render.fps_base = 1.0
    scene.render.use_border = False
    scene.render.use_crop_to_border = False
    scene.frame_start = clip["frames"][0]["frame"]
    scene.frame_end = clip["frames"][-1]["frame"]
    colors = {name: material(name, rgb) for name, rgb in {
        "body": (0.12, 0.43, 0.92), "shoe": (0.08, 0.74, 0.85),
        "pelvis": (1.0, 0.45, 0.08), "head": (0.92, 0.18, 0.20),
        "palm": (0.1, 0.9, 0.3), "floor": (0.3, 0.3, 0.32),
    }.items()}
    if stage is None:
        bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, -0.04))
        floor = bpy.context.object
        floor.name = "Ground"
        floor.scale = (12, 12, 0.08)
        floor.data.materials.append(colors["floor"])
        cameras, scopes = make_cameras(clip, rig, ids)
    else:
        from stage_scene import build_environment
        floor, cameras, scopes = build_environment(bpy, scene, stage, colors, ids)
    actors = {pid: make_actor(pid, capsules, colors) for pid in ids}
    bpy.context.view_layer.update()
    return {"scene": scene, "rig": rig, "capsules": capsules,
            "floor": floor, "cameras": cameras, "scopes": scopes,
            "actors": actors, "ids": ids, "stage": stage}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=ROOT / "data/pose_scene.json")
    parser.add_argument("--frames", help="Comma-separated original frame IDs; omitted means every frame")
    parser.add_argument("--output-name", help="Separate render directory and observations basename")
    parser.add_argument("--overwrite", action="store_true", help="Replace this named run's generated outputs")
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = parser.parse_args(argv)
    source = args.source.expanduser().resolve()
    source_relative = source.relative_to(ROOT)
    source_bytes = source.read_bytes()
    clip = json.loads(source_bytes)
    if "stage" in clip:
        raise ValueError("Box-stage perspective capture/annotations are not implemented by this "
                         "orthographic capture entry point. Use inspection_scene.py for the room export.")
    selected = select_frames(clip, args.frames)
    name = require_name(args.output_name or source.stem, "Output name")
    if name == "pose_scene" and source_relative != Path("data/pose_scene.json"):
        raise ValueError("pose_scene outputs belong to the preserved static fixture")
    out = owned_path(Path("renders") / name)
    labels = owned_path(Path("data") / f"{name}_observations.json")
    report = owned_path(Path("data") / f"{name}_report.json")
    blendfile = owned_path(Path("scenes") / f"{name}.blend")
    if source in (labels, report):
        raise ValueError("Output would overwrite the input manifest")
    occupied = [path for path in (out, labels, report, blendfile) if path.exists()]
    if occupied and not args.overwrite:
        raise ValueError("Output already exists; choose a new --output-name or explicitly --overwrite: "
                         + ", ".join(str(path) for path in occupied))
    if out.exists() and not out.is_dir():
        raise ValueError(f"Render directory is not a directory: {out}")
    for path in (labels, report):
        if path.exists() and not path.is_file():
            raise ValueError(f"Output is not a regular file: {path}")
    ids = sorted({person["id"] for frame in clip["frames"] for person in frame["people"]})
    camera_names = ["front", "diagonal", "feet", *(f"shoe_{pid}" for pid in ids)]
    # Check every intended image destination before invalidating a prior result.
    for frame in selected:
        for camera_name in camera_names:
            target = owned_path(Path("renders") / name / f"{camera_name}_{frame['frame']:04d}.png")
            if target.exists() and not target.is_file():
                raise ValueError(f"Image target is not a file: {target}")
    out.mkdir(parents=True, exist_ok=True)
    labels.parent.mkdir(parents=True, exist_ok=True)
    # An interrupted overwrite may leave older images. Only a completed
    # observation file with image hashes identifies a successful new render.
    labels.unlink(missing_ok=True)
    report.unlink(missing_ok=True)
    started = time.perf_counter()
    built = build_scene(clip)
    scene, rig, capsules = built["scene"], built["rig"], built["capsules"]
    floor, cameras, scopes, actors = (built[k] for k in ("floor", "cameras", "scopes", "actors"))
    calibration = {}
    for camera_name, (cam, size) in cameras.items():
        calibration[camera_name] = {
            "projection": "orthographic", "resolution": list(size),
            "ortho_scale": cam.data.ortho_scale,
            "matrix_world": [list(row) for row in cam.matrix_world],
            "sensor_fit": "HORIZONTAL", "shift": [0.0, 0.0],
            "pixel_aspect": [1.0, 1.0], "resolution_percentage": 100,
        }
    truth_frames = []
    for ordinal, frame in enumerate(selected, 1):
        frame_no = frame["frame"]
        scene.frame_set(frame_no)
        present = {person["id"] for person in frame["people"]}
        for pid, parts in actors.items():
            for objects in parts.values():
                for obj in objects:
                    if obj is not None:
                        obj.hide_render = pid not in present
        people_truth = []
        states = []
        for person in frame["people"]:
            positions, orientations = rig.forward(person["local_rotations"], person["root_position"])
            surface = evaluate_surface(positions, orientations, capsules)
            if surface["minimum_clearance"] < -1e-7:
                raise ValueError(f"Ground penetration: frame {frame_no}, {person['id']}")
            set_actor(actors[person["id"]], positions, surface, capsules)
            states.append((person["id"], positions, surface))
            people_truth.append({
                "id": person["id"], "intent_label": person.get("intent_label"),
                "root_position": person["root_position"], "local_rotations": person["local_rotations"],
                "joints_world": {joint: list(value) for joint, value in positions.items()},
                "orientations_world": {joint: list(value) for joint, value in orientations.items()},
                "surface_floor_clearances": surface["clearances"],
                "shoe_region_samples": surface["shoe_region_samples"],
            })
        bpy.context.view_layer.update()
        depsgraph = bpy.context.evaluated_depsgraph_get()
        audit = {"shoe_vertices_checked": 0, "body_primitives_checked": 0,
                 "max_shoe_vertex_error_m": 0.0, "max_body_transform_error_m": 0.0,
                 "max_shoe_clearance_error_m": 0.0}
        for pid, positions, surface in states:
            measured = audit_actor(actors[pid], positions, surface, capsules, depsgraph)
            for key, value in measured.items():
                audit[key] = max(audit[key], value) if key.startswith("max_") else audit[key] + value
        ray_geometry = build_frame_ray_index(actors, present, floor, depsgraph)
        truth = {"frame": frame_no, "sample_index": frame_no - 1,
                 "time_seconds": (frame_no - 1) / clip["fps"],
                 "people": people_truth, "views": {}, "geometry_audit": audit,
                 "surface_ray_geometry": {"object_owners": ray_geometry["object_owners"],
                                          "triangle_count": len(ray_geometry["polygons"])}}
        for camera_name, (cam, size) in cameras.items():
            scene.camera = cam
            scene.render.resolution_x, scene.render.resolution_y = size
            image_path = out / f"{camera_name}_{frame_no:04d}.png"
            scene.render.filepath = str(image_path)
            bpy.ops.render.render(write_still=True)
            projections = {}
            surface_rays = {}
            for person in people_truth:
                projected = {}
                rays = {}
                for joint, xyz in person["joints_world"].items():
                    uv = world_to_camera_view(scene, cam, Vector(xyz))
                    projected[joint] = [uv.x * size[0], (1 - uv.y) * size[1]]
                    rays[joint] = sample_surface_ray(ray_geometry, xyz, calibration[camera_name], person["id"])
                projections[person["id"]] = projected
                surface_rays[person["id"]] = rays
            truth["views"][camera_name] = {
                "image": str(image_path.relative_to(ROOT)),
                "sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
                "joints_projected_pixels": projections,
                "joint_surface_rays": surface_rays,
            }
        truth_frames.append(truth)
        print(f"RENDER_FRAME_PASS {ordinal}/{len(selected)} source_frame={frame_no} "
              f"t={truth['time_seconds']:.6f}s", flush=True)
    result = {
        "schema": "dancemotion.observation.v2", "fps": clip["fps"],
        "surface_geometry": surface_specification(rig),
        "source_manifest": str(source_relative),
        "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "render_selection": {"source_frame_numbers": [f["frame"] for f in clip["frames"]],
                             "rendered_frame_numbers": [f["frame"] for f in selected]},
        "rig": {name: {"parent": joint.parent, "offset": list(joint.offset)}
                for name, joint in rig.joints.items()},
        "cameras": calibration, "camera_scope": scopes, "frames": truth_frames,
        "surface_ray_semantics": SURFACE_RAY_SEMANTICS,
        "render_seconds": time.perf_counter() - started,
        "renderer": {"blender_version": bpy.app.version_string, "engine": scene.render.engine,
                     "state_update": "direct_fk_per_rendered_sample"},
        "annotation_semantics": "Projected joint centers; visibility and support forces are not inferred.",
    }
    if source.read_bytes() != source_bytes:
        raise RuntimeError("Source changed during rendering; observations were not committed")
    if len(clip["frames"]) == 1:
        blendfile.parent.mkdir(parents=True, exist_ok=True)
        scene.camera = cameras["front"][0]
        scene.render.resolution_x, scene.render.resolution_y = cameras["front"][1]
        bpy.ops.wm.save_as_mainfile(filepath=str(blendfile))
    write_json(labels, result)
    print("SCENE_RENDER_SUCCESS")
    print("People:", len(ids), "Frames:", len(selected), "of", len(clip["frames"]))
    print("Rendered views:", len(selected) * len(cameras))
    print("Images:", out)
    print("Ground truth:", labels)
    print("Render seconds:", round(result["render_seconds"], 3))
    print("Scene:", blendfile if len(clip["frames"]) == 1 else
          "Not saved by capture renderer; use inspection_scene.py for a derived playback export")


if __name__ == "__main__":
    main()
