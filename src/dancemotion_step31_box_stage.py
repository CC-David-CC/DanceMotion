#!/usr/bin/env python3
"""Install DanceMotion Step 31's bounded box-room stage on the Step 30 checkpoint.

Run from ~/Projects/DanceMotion with --check or --apply.
Replaces render_scene.py and inspection_scene.py with complete guarded backups.
Adds the explicit box-stage source generator, environment adapter, tests and guide.
No dependencies, network, training, rendering or privileged commands are executed.
Existing generated data and native scenes are preserved. Read docs/step31_box_stage.md.

Do not edit concurrently. This is not a multi-file atomic transaction.
Failure rollback is best-effort and hash-guarded to preserve later modifications.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

BASELINE = {'src/body_geometry.py': 'e6daed22fdc1c696c3cf8b3c4c7ce9853815d38ed18f7667e34f5a34ba34b8a4',
 'src/camera_geometry.py': '25741bf58797f17d425ae28819b319c13bfef8a71bd8986cb88def8bdf5c999f',
 'src/contact.py': 'df91ce02f8ae1041d8b3b9412d5691091107b0435831dd31c2f946ad562b8fe1',
 'src/encode_releve_sequence.py': '38cdb590d72527fc568ed7fcc2ba50094ea5b1e733bbc504f105f177e0fe55b2',
 'src/first_surface.py': '61aafdafe8dcbda3c900fd6700ffb7e11d77a373ab0123c560470a64b3e4a95c',
 'src/foot_states.py': '5c09c6ad0699f3a9fc2a7e84dd95b969c723e6b60d5234870f2c5cdb55363e45',
 'src/inspection_scene.py': '37dbb9f0d11485cfddbf3d3b0499a7f0b990fd3f37dd3d9b86d18871ffe226b8',
 'src/kinematics.py': '79be92e3f0080e7178fafc04d4e8864f99c0117138dbb3ac25090f93466551ec',
 'src/make_occlusion_sequence.py': '8503a8ee2bae466200053bd2bc4973ddabdee212f4dae11755a00e5200d2c5de',
 'src/make_pose_scene.py': '5a6cf29964a7e16251b7123ae6c226d54aacb98c85567c22c1760b36de66e508',
 'src/make_releve_sequence.py': '4fe9e39f0dfee1ff8ca2c2e5db443b0c61f871482921b75f165030888c4f327f',
 'src/mesh_rays.py': '50f36b7d28ede2ade976bfce79e7100ad7f6d177cb743699a263f2fa8b6b6b05',
 'src/orthographic_lift.py': '3df558629c66dc851442646da1ec0195cd52b76d530c2ad5dc94c078c87c51ba',
 'src/render_scene.py': '3015e625f6d06d8c7c1ec36206b1ef89319de6b286cb878d5ff4f8499de695f0',
 'src/run_lifting_baseline.py': '7ef077c03f7b11e9c71018383ec85aab71051b7505c4d08e09b5fb38ee6309c1',
 'src/scene_contract.py': '64340aad14c1c202198ec0832fb30c40ffbe6d48b302e6eaa4baf9a81bea3bcd',
 'src/shoe_geometry.py': '7bdb35f0b74764fc93c92417538c129f668827ea810d98977373a7ecf84eb20f',
 'src/surface_geometry.py': 'bbebd57c0d2096125cf89f333459ab877c63ced130c97490686740c1e96378be',
 'src/verify_occlusion_sequence.py': 'fccdc830d27d4479e55ffe5711566820f1b0a39efb4034ad4abb1f9c99f98316',
 'src/verify_releve_sequence.py': 'e4f9f0c29e7b76380bcbb74698e5bb48cfa83ccd4506b4b65d86070c83dd6fcc',
 'src/verify_scene_observations.py': 'f498e839634bc906fbcff80e0480c82ffc3bc2a124a734dac7424d4096a9e7d6',
 'tests/test_anatomical_axes.py': 'aab243b3eb0d5872bc4b58d0fb5ee8f66fd92e8da263e3abc30317301323ea67',
 'tests/test_body_geometry.py': '5c3ea0d39760250bb87755bd79c570b078ee8d2c45205efb5603566091ad9174',
 'tests/test_contact.py': '7161b17387196db74f639ade360cecb0e3da8031fb8de8a77888eeae0a484a9d',
 'tests/test_feet.py': '3f5cd58411a5934da67d51f68f0e927fc7bfb78603855a6889f024272b642915',
 'tests/test_first_surface.py': '3a0a0e2883dc7bf4fe943adf9d1837f2509bbf79c2b40bb19d983c0e721c4cd7',
 'tests/test_foot_states.py': 'c97ea3aacd8ace058263c30b93db09510eebb986cbfa19228708b91b740b8bff',
 'tests/test_handstand.py': '173045294a1eda2b13a738ac2eb9e7a98d7e4bcf4282c330d75e7529b8535dfd',
 'tests/test_inspection_scene.py': '770e017bf6b8ac13c88194aff067911062ec2e7d783099527de8e7dfd2b37d1a',
 'tests/test_inversion.py': 'c3041c274df18cefadb887f07c59c93cf10e127a469950a36c77e3ca62324dd8',
 'tests/test_kinematics.py': 'f4cb92a2863d593f82065c6b745a3eb2ae0014b8ff6d7b71fe64003fbefca768',
 'tests/test_lifting_baseline.py': '173e1384a2a98e74f26535ab46b67d4676acc4513226bc6855689de3674822e4',
 'tests/test_mesh_rays.py': 'e66bd05d5449cf98dd8be0375d5f2ec7b07b54c7d99a3c1617a5ebbc4834ef1c',
 'tests/test_occlusion_observations.py': 'f40782e9330382892505180bfa3ccc4c7308f03eb93699600d999ebe0878e2b9',
 'tests/test_occlusion_sequence.py': '8ccf79d225accc0dac7aa8ec7b572c0ac98daa6a5af13787f0fcb3c63c31334d',
 'tests/test_orthographic_lift.py': '71126d524a7d4f52fa8aec6a14f1fa1958d7208e2b0ba11156ed6fea57a2f2ac',
 'tests/test_releve_observations.py': '9d4ae129329f2514e73d71adba9315d5c86f963f9a4cb3a62a9121acf1f9cd43',
 'tests/test_releve_sequence.py': '4d5f63d7f340de7db71a3c79a9f9ec9e68097b9be330ebd419bcb443142e0550',
 'tests/test_scene_contract.py': '9f6efe959d1ac5d99877766bb8904668c2763b675dbcfe8a81d4687659382ea3',
 'tests/test_scene_projection.py': 'c94dc3c97603c11aa37e3c7c2a2da30cc139e86cbe19330687238bfcb25d48a0',
 'tests/test_shoe_geometry.py': '235c5a552f3849e99e095b9614e4fab92eb015515550c4460713d8d57ce76799',
 'tests/test_shoe_surface.py': 'a301699701bb6c2df3b3c7a72fe40ce473efe457ffa2795b1cbc65ace4874cf1',
 'tests/test_shoe_views.py': '2ec51dd94da63bd9712367ff7cafbe92d9c80e1ab81e01d382d59d1198f3bd98',
 'tests/test_surface_geometry.py': 'f57680d4f606288063146fcc6d827c8e96c6351ef9e3db71cb655f876a7bcc02'}

PAYLOAD = {'src/render_scene.py': '"""Render canonical scene samples; audit actual evaluated Blender geometry.\n'
                        '\n'
                        'Use Blender --python-exit-code 1 --python src/render_scene.py -- [options].\n'
                        'Each sample directly sets the entire body and its shoes from FK. Capture\n'
                        'outputs stay unchanged. inspection_scene.py exports separate native playback.\n'
                        '"""\n'
                        'import argparse\n'
                        'import hashlib\n'
                        'import json\n'
                        'import math\n'
                        'import os\n'
                        'import sys\n'
                        'import tempfile\n'
                        'import time\n'
                        'from pathlib import Path\n'
                        '\n'
                        'import bpy\n'
                        'from bpy_extras.object_utils import world_to_camera_view\n'
                        'from mathutils import Vector\n'
                        '\n'
                        'ROOT = Path(__file__).resolve().parents[1]\n'
                        'sys.path.insert(0, str(ROOT / "src"))\n'
                        'from kinematics import make_dancer\n'
                        'from first_surface import SURFACE_RAY_SEMANTICS, make_surface_ray, '
                        'orthographic_segment\n'
                        'from mesh_rays import MeshRayIndex\n'
                        'from scene_contract import require_name, select_frames, surface_specification\n'
                        'from shoe_geometry import shoe_mesh\n'
                        'from surface_geometry import body_capsules, evaluate_surface\n'
                        '\n'
                        '\n'
                        'def owned_path(relative):\n'
                        '    path = ROOT / relative\n'
                        '    for component in (path, *path.parents):\n'
                        '        if component == ROOT:\n'
                        '            break\n'
                        '        if component.is_symlink():\n'
                        '            raise ValueError(f"Refusing symlink output: {component}")\n'
                        '    path.resolve().relative_to(ROOT)\n'
                        '    return path\n'
                        '\n'
                        '\n'
                        'def material(name, rgb):\n'
                        '    result = bpy.data.materials.new(name)\n'
                        '    result.diffuse_color = (*rgb, 1)\n'
                        '    return result\n'
                        '\n'
                        '\n'
                        'def sphere(name, radius, color):\n'
                        '    bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, radius=1)\n'
                        '    obj = bpy.context.object\n'
                        '    obj.name = name\n'
                        '    obj.scale = (radius,) * 3\n'
                        '    obj.data.materials.append(color)\n'
                        '    return obj\n'
                        '\n'
                        '\n'
                        'def rod(name, radius, color):\n'
                        '    bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=1, depth=1)\n'
                        '    obj = bpy.context.object\n'
                        '    obj.name = name\n'
                        '    obj.scale = (radius, radius, 1)\n'
                        '    obj.data.materials.append(color)\n'
                        '    return obj\n'
                        '\n'
                        '\n'
                        'def make_actor(pid, capsules, colors):\n'
                        '    parts = {}\n'
                        '    for capsule in capsules:\n'
                        '        name = capsule.name\n'
                        '        color = (colors["palm"] if name.endswith("palm_pad") else\n'
                        '                 colors["head"] if name == "head_volume" else\n'
                        '                 colors["pelvis"] if name == "pelvis_volume" else colors["body"])\n'
                        '        prefix = f"{pid}.{name}"\n'
                        '        start = sphere(prefix + ".start", capsule.radius, color)\n'
                        '        end = body = None\n'
                        '        if capsule.start != capsule.end:\n'
                        '            end = sphere(prefix + ".end", capsule.radius, color)\n'
                        '            body = rod(prefix + ".body", capsule.radius, color)\n'
                        '        parts[name] = (start, end, body)\n'
                        '    for side in ("left", "right"):\n'
                        '        mesh = bpy.data.meshes.new(f"{pid}.{side}.shoe_mesh")\n'
                        '        obj = bpy.data.objects.new(f"{pid}.{side}.shoe", mesh)\n'
                        '        bpy.context.collection.objects.link(obj)\n'
                        '        mesh.materials.append(colors["shoe"])\n'
                        '        parts[f"shoe.{side}"] = (obj, None, None)\n'
                        '    return parts\n'
                        '\n'
                        '\n'
                        'def set_actor(parts, positions, surface, capsules):\n'
                        '    for capsule in capsules:\n'
                        '        start, end, body = parts[capsule.name]\n'
                        '        a = Vector(positions[capsule.start])\n'
                        '        b = Vector(positions[capsule.end])\n'
                        '        start.location = a\n'
                        '        if end is not None:\n'
                        '            end.location = b\n'
                        '            delta = b - a\n'
                        '            if delta.length < 1e-9:\n'
                        '                raise ValueError(f"Collapsed nonzero capsule: {capsule.name}")\n'
                        '            body.location = (a + b) / 2\n'
                        '            body.rotation_mode = "QUATERNION"\n'
                        '            body.rotation_quaternion = delta.to_track_quat("Z", "Y")\n'
                        '            body.scale = (capsule.radius, capsule.radius, delta.length)\n'
                        '    for side, shoe in surface["shoes"].items():\n'
                        '        mesh = parts[f"shoe.{side}"][0].data\n'
                        '        mesh.clear_geometry()\n'
                        '        mesh.from_pydata(shoe["vertices"], [], shoe["faces"])\n'
                        '        mesh.update()\n'
                        '\n'
                        '\n'
                        'def audit_actor(parts, positions, surface, capsules, depsgraph):\n'
                        '    """Check evaluated transforms and all evaluated shoe vertices.\n'
                        '\n'
                        '    Uses https://docs.blender.org/api/5.0/bpy.types.Depsgraph.html .\n'
                        '    Capsule surfaces remain analytic approximations: these checks audit\n'
                        '    centers, radii and segment endpoints of their rendered primitives.\n'
                        '    """\n'
                        '    audit = {"shoe_vertices_checked": 0, "body_primitives_checked": 0,\n'
                        '             "max_shoe_vertex_error_m": 0.0, "max_body_transform_error_m": 0.0,\n'
                        '             "max_shoe_clearance_error_m": 0.0}\n'
                        '    def finite(values, label):\n'
                        '        if not all(math.isfinite(value) for value in values):\n'
                        '            raise RuntimeError(f"Nonfinite evaluated Blender geometry: {label}")\n'
                        '\n'
                        '    body_error = 0.0\n'
                        '    for capsule in capsules:\n'
                        '        start, end, body = parts[capsule.name]\n'
                        '        endpoints = [(start, positions[capsule.start])]\n'
                        '        if end is not None:\n'
                        '            endpoints.append((end, positions[capsule.end]))\n'
                        '        for obj, expected_center in endpoints:\n'
                        '            matrix = obj.evaluated_get(depsgraph).matrix_world\n'
                        '            finite((value for row in matrix for value in row), obj.name)\n'
                        '            finite(matrix.to_scale(), obj.name + " scale")\n'
                        '            body_error = max(body_error,\n'
                        '                             math.dist(matrix.translation, expected_center),\n'
                        '                             *(abs(x - capsule.radius) for x in '
                        'matrix.to_scale()))\n'
                        '            audit["body_primitives_checked"] += 1\n'
                        '        if body is not None:\n'
                        '            matrix = body.evaluated_get(depsgraph).matrix_world\n'
                        '            finite((value for row in matrix for value in row), body.name)\n'
                        '            finite(matrix.to_scale(), body.name + " scale")\n'
                        '            for z, joint in ((-0.5, capsule.start), (0.5, capsule.end)):\n'
                        '                endpoint = matrix @ Vector((0, 0, z))\n'
                        '                finite(endpoint, body.name + " endpoint")\n'
                        '                body_error = max(body_error, math.dist(endpoint, '
                        'positions[joint]))\n'
                        '            body_error = max(body_error,\n'
                        '                             abs(matrix.to_scale().x - capsule.radius),\n'
                        '                             abs(matrix.to_scale().y - capsule.radius))\n'
                        '            audit["body_primitives_checked"] += 1\n'
                        '    audit["max_body_transform_error_m"] = body_error\n'
                        '    for side, shoe in surface["shoes"].items():\n'
                        '        evaluated = parts[f"shoe.{side}"][0].evaluated_get(depsgraph)\n'
                        '        mesh = evaluated.data\n'
                        '        if len(mesh.vertices) != len(shoe["vertices"]) or len(mesh.polygons) != '
                        'len(shoe["faces"]):\n'
                        '            raise RuntimeError(f"Evaluated shoe topology count changed: {side}")\n'
                        '        for polygon, expected in zip(mesh.polygons, shoe["faces"]):\n'
                        '            if tuple(polygon.vertices) != tuple(expected):\n'
                        '                raise RuntimeError(f"Evaluated shoe topology changed: {side}")\n'
                        '        minimum_z = math.inf\n'
                        '        for vertex, expected in zip(mesh.vertices, shoe["vertices"]):\n'
                        '            world = evaluated.matrix_world @ vertex.co\n'
                        '            finite(world, side + " shoe vertex")\n'
                        '            error = math.dist(world, expected)\n'
                        '            audit["max_shoe_vertex_error_m"] = '
                        'max(audit["max_shoe_vertex_error_m"], error)\n'
                        '            minimum_z = min(minimum_z, world.z)\n'
                        '            audit["shoe_vertices_checked"] += 1\n'
                        '        error = abs(minimum_z - surface["clearances"][f"{side}_shoe"])\n'
                        '        audit["max_shoe_clearance_error_m"] = '
                        'max(audit["max_shoe_clearance_error_m"], error)\n'
                        '    for key, value in audit.items():\n'
                        '        if key.startswith("max_") and (not math.isfinite(value) or value > 1e-6):\n'
                        '            raise RuntimeError(f"Blender geometry audit failed: {key}={value} m")\n'
                        '    return audit\n'
                        '\n'
                        '\n'
                        'def build_frame_ray_index(actors, present, floor, depsgraph):\n'
                        '    """Index actual evaluated world triangles, excluding absent actors.\n'
                        '\n'
                        'Mesh tessellation API: https://docs.blender.org/api/5.0/bpy.types.Mesh.html\n'
                        'The analytic capsules are not substituted for the rendered primitive meshes.\n'
                        '"""\n'
                        '    objects = [(None, floor)]\n'
                        '    for pid in sorted(present):\n'
                        '        for parts in actors[pid].values():\n'
                        '            objects.extend((pid, obj) for obj in parts if obj is not None)\n'
                        '    vertices, polygons, face_owners = [], [], []\n'
                        '    object_owners = {}\n'
                        '    for owner, obj in objects:\n'
                        '        if obj.hide_render or obj.type != "MESH" or obj.name in object_owners:\n'
                        '            raise RuntimeError(f"Invalid active render-mesh registry entry: '
                        '{obj.name}")\n'
                        '        object_owners[obj.name] = owner\n'
                        '        evaluated = obj.evaluated_get(depsgraph)\n'
                        '        mesh = evaluated.data\n'
                        '        mesh.calc_loop_triangles()\n'
                        '        offset = len(vertices)\n'
                        '        world = [tuple(evaluated.matrix_world @ vertex.co) for vertex in '
                        'mesh.vertices]\n'
                        '        if not world or not all(math.isfinite(x) for vertex in world for x in '
                        'vertex):\n'
                        '            raise RuntimeError(f"Invalid evaluated ray geometry: {obj.name}")\n'
                        '        vertices.extend(world)\n'
                        '        for triangle in mesh.loop_triangles:\n'
                        '            polygons.append(tuple(offset + index for index in triangle.vertices))\n'
                        '            face_owners.append((owner, obj.name))\n'
                        '    for obj in bpy.context.scene.objects:\n'
                        '        if obj.type == "MESH" and not obj.hide_render and obj.name not in '
                        'object_owners:\n'
                        '            raise RuntimeError(f"Render-enabled scene mesh is outside the '
                        'surface-ray registry: {obj.name}")\n'
                        '    if not polygons:\n'
                        '        raise RuntimeError("No evaluated triangles for surface rays")\n'
                        '    return {"index": MeshRayIndex(vertices, polygons, [name for owner, name in '
                        'face_owners]),\n'
                        '            "vertices": vertices, "polygons": polygons, "face_owners": '
                        'face_owners,\n'
                        '            "object_owners": object_owners}\n'
                        '\n'
                        '\n'
                        'def sample_surface_ray(geometry, point, camera_spec, target_owner):\n'
                        '    segment = orthographic_segment(point, camera_spec)\n'
                        '    hit = None\n'
                        '    if segment["classification"] == "query":\n'
                        '        result = geometry["index"].ray_cast(\n'
                        '            segment["origin_world"], segment["direction_world"], '
                        'segment["max_distance_m"])\n'
                        '        if result is not None:\n'
                        '            position, index, distance = result\n'
                        '            owner, object_name = geometry["face_owners"][index]\n'
                        '            hit = {"owner_id": owner, "object_name": object_name,\n'
                        '                   "triangle_world": [list(geometry["vertices"][i]) for i in '
                        'geometry["polygons"][index]],\n'
                        '                   "position_world": list(position), "distance_m": distance}\n'
                        '    return make_surface_ray(point, camera_spec, target_owner, hit, '
                        'geometry["object_owners"])\n'
                        '\n'
                        '\n'
                        'def camera(name, location, target, scale):\n'
                        '    bpy.ops.object.camera_add(location=location)\n'
                        '    obj = bpy.context.object\n'
                        '    obj.name = name\n'
                        '    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", '
                        '"Y").to_euler()\n'
                        '    obj.data.type = "ORTHO"\n'
                        '    obj.data.ortho_scale = scale\n'
                        '    obj.data.sensor_fit = "HORIZONTAL"\n'
                        '    obj.data.shift_x = obj.data.shift_y = 0.0\n'
                        '    return obj\n'
                        '\n'
                        '\n'
                        'def make_cameras(clip, rig, ids):\n'
                        '    cameras = {\n'
                        '        "front": (camera("front", (0, 7, 2.4), (0, 0, 1.0), 5.8), (1100, 750)),\n'
                        '        "diagonal": (camera("diagonal", (5, 6, 2.5), (0, 0, 1.0), 6.4), (1100, '
                        '750)),\n'
                        '        "feet": (camera("feet", (0, 3.8, 0.7), (0, 0, 0.28), 5.6), (1400, 450)),\n'
                        '    }\n'
                        '    scopes = {\n'
                        '        "front": {"purpose": "scene", "target_ids": ids, "coverage": "body"},\n'
                        '        "diagonal": {"purpose": "scene", "target_ids": ids, "coverage": "body"},\n'
                        '        "feet": {"purpose": "diagnostic", "target_ids": ids, "coverage": "shoes"},\n'
                        '    }\n'
                        '    # Fit the complete original clip even for a sparse render selection.\n'
                        '    # These truth-fitted diagnostic cameras are privileged inspection aids.\n'
                        '    points_by_id = {pid: [] for pid in ids}\n'
                        '    for frame in clip["frames"]:\n'
                        '        for person in frame["people"]:\n'
                        '            positions, orientations = rig.forward(person["local_rotations"], '
                        'person["root_position"])\n'
                        '            for side in ("left", "right"):\n'
                        '                vertices, _ = shoe_mesh(positions, orientations, side)\n'
                        '                points_by_id[person["id"]].extend(Vector(vertex) for vertex in '
                        'vertices)\n'
                        '    for pid, points in points_by_id.items():\n'
                        '        lower = Vector([min(p[axis] for p in points) for axis in range(3)])\n'
                        '        upper = Vector([max(p[axis] for p in points) for axis in range(3)])\n'
                        '        points.extend(Vector((x, y, 0)) for x in (lower.x, upper.x) for y in '
                        '(lower.y, upper.y))\n'
                        '        lower = Vector([min(p[axis] for p in points) for axis in range(3)])\n'
                        '        upper = Vector([max(p[axis] for p in points) for axis in range(3)])\n'
                        '        target = (lower + upper) / 2\n'
                        '        name = f"shoe_{pid}"\n'
                        '        cam = camera(name, target + Vector((6.0, 4.8, 2.7)), target, 1.0)\n'
                        '        width, height = 950, 650\n'
                        '        world_to_view = cam.rotation_euler.to_matrix().transposed()\n'
                        '        local = [world_to_view @ (point - target) for point in points]\n'
                        '        required_width = 2 * max(abs(point.x) for point in local)\n'
                        '        required_height = 2 * max(abs(point.y) for point in local)\n'
                        '        cam.data.ortho_scale = 1.30 * max(required_width, required_height * width / '
                        'height)\n'
                        '        cameras[name] = (cam, (width, height))\n'
                        '        scopes[name] = {"purpose": "diagnostic", "target_ids": [pid], "coverage": '
                        '"shoes"}\n'
                        '    return cameras, scopes\n'
                        '\n'
                        '\n'
                        'def write_json(path, value):\n'
                        '    path.parent.mkdir(parents=True, exist_ok=True)\n'
                        '    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)\n'
                        '    try:\n'
                        '        with os.fdopen(fd, "w") as stream:\n'
                        '            json.dump(value, stream, indent=2, allow_nan=False)\n'
                        '            stream.write("\\n")\n'
                        '        os.replace(temporary, path)\n'
                        '    finally:\n'
                        '        Path(temporary).unlink(missing_ok=True)\n'
                        '\n'
                        '\n'
                        'def build_scene(clip):\n'
                        '    """Build the shared canonical scene for capture or a derived inspection '
                        'export.\n'
                        '\n'
                        '    Cameras, geometry, materials and render settings have the same construction\n'
                        '    path. The returned objects are owned by this fresh Blender scene.\n'
                        '    """\n'
                        '    select_frames(clip)  # Validate before deleting any scene objects.\n'
                        '    stage = clip.get("stage")\n'
                        '    if "stage" in clip:\n'
                        '        from box_stage import validate_stage\n'
                        '        validate_stage(stage)\n'
                        '    ids = sorted({person["id"] for frame in clip["frames"] for person in '
                        'frame["people"]})\n'
                        '    rig = make_dancer()\n'
                        '    capsules = body_capsules(rig)\n'
                        '    bpy.ops.object.select_all(action="SELECT")\n'
                        '    bpy.ops.object.delete(use_global=False)\n'
                        '    scene = bpy.context.scene\n'
                        '    scene.render.engine = "BLENDER_WORKBENCH"\n'
                        '    scene.render.image_settings.file_format = "PNG"\n'
                        '    scene.render.image_settings.color_mode = "RGB"\n'
                        '    scene.render.resolution_percentage = 100\n'
                        '    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1\n'
                        '    scene.display.shading.color_type = "MATERIAL"\n'
                        '    scene.render.fps = clip["fps"]\n'
                        '    scene.render.fps_base = 1.0\n'
                        '    scene.render.use_border = False\n'
                        '    scene.render.use_crop_to_border = False\n'
                        '    scene.frame_start = clip["frames"][0]["frame"]\n'
                        '    scene.frame_end = clip["frames"][-1]["frame"]\n'
                        '    colors = {name: material(name, rgb) for name, rgb in {\n'
                        '        "body": (0.12, 0.43, 0.92), "shoe": (0.08, 0.74, 0.85),\n'
                        '        "pelvis": (1.0, 0.45, 0.08), "head": (0.92, 0.18, 0.20),\n'
                        '        "palm": (0.1, 0.9, 0.3), "floor": (0.3, 0.3, 0.32),\n'
                        '    }.items()}\n'
                        '    if stage is None:\n'
                        '        bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, -0.04))\n'
                        '        floor = bpy.context.object\n'
                        '        floor.name = "Ground"\n'
                        '        floor.scale = (12, 12, 0.08)\n'
                        '        floor.data.materials.append(colors["floor"])\n'
                        '        cameras, scopes = make_cameras(clip, rig, ids)\n'
                        '    else:\n'
                        '        from stage_scene import build_environment\n'
                        '        floor, cameras, scopes = build_environment(bpy, scene, stage, colors, ids)\n'
                        '    actors = {pid: make_actor(pid, capsules, colors) for pid in ids}\n'
                        '    bpy.context.view_layer.update()\n'
                        '    return {"scene": scene, "rig": rig, "capsules": capsules,\n'
                        '            "floor": floor, "cameras": cameras, "scopes": scopes,\n'
                        '            "actors": actors, "ids": ids, "stage": stage}\n'
                        '\n'
                        '\n'
                        'def main():\n'
                        '    parser = argparse.ArgumentParser(description=__doc__)\n'
                        '    parser.add_argument("source", type=Path, nargs="?", default=ROOT / '
                        '"data/pose_scene.json")\n'
                        '    parser.add_argument("--frames", help="Comma-separated original frame IDs; '
                        'omitted means every frame")\n'
                        '    parser.add_argument("--output-name", help="Separate render directory and '
                        'observations basename")\n'
                        '    parser.add_argument("--overwrite", action="store_true", help="Replace this '
                        'named run\'s generated outputs")\n'
                        '    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []\n'
                        '    args = parser.parse_args(argv)\n'
                        '    source = args.source.expanduser().resolve()\n'
                        '    source_relative = source.relative_to(ROOT)\n'
                        '    source_bytes = source.read_bytes()\n'
                        '    clip = json.loads(source_bytes)\n'
                        '    if "stage" in clip:\n'
                        '        raise ValueError("Box-stage perspective capture/annotations are not '
                        'implemented by this "\n'
                        '                         "orthographic capture entry point. Use inspection_scene.py '
                        'for the room export.")\n'
                        '    selected = select_frames(clip, args.frames)\n'
                        '    name = require_name(args.output_name or source.stem, "Output name")\n'
                        '    if name == "pose_scene" and source_relative != Path("data/pose_scene.json"):\n'
                        '        raise ValueError("pose_scene outputs belong to the preserved static '
                        'fixture")\n'
                        '    out = owned_path(Path("renders") / name)\n'
                        '    labels = owned_path(Path("data") / f"{name}_observations.json")\n'
                        '    report = owned_path(Path("data") / f"{name}_report.json")\n'
                        '    blendfile = owned_path(Path("scenes") / f"{name}.blend")\n'
                        '    if source in (labels, report):\n'
                        '        raise ValueError("Output would overwrite the input manifest")\n'
                        '    occupied = [path for path in (out, labels, report, blendfile) if '
                        'path.exists()]\n'
                        '    if occupied and not args.overwrite:\n'
                        '        raise ValueError("Output already exists; choose a new --output-name or '
                        'explicitly --overwrite: "\n'
                        '                         + ", ".join(str(path) for path in occupied))\n'
                        '    if out.exists() and not out.is_dir():\n'
                        '        raise ValueError(f"Render directory is not a directory: {out}")\n'
                        '    for path in (labels, report):\n'
                        '        if path.exists() and not path.is_file():\n'
                        '            raise ValueError(f"Output is not a regular file: {path}")\n'
                        '    ids = sorted({person["id"] for frame in clip["frames"] for person in '
                        'frame["people"]})\n'
                        '    camera_names = ["front", "diagonal", "feet", *(f"shoe_{pid}" for pid in ids)]\n'
                        '    # Check every intended image destination before invalidating a prior result.\n'
                        '    for frame in selected:\n'
                        '        for camera_name in camera_names:\n'
                        '            target = owned_path(Path("renders") / name / '
                        'f"{camera_name}_{frame[\'frame\']:04d}.png")\n'
                        '            if target.exists() and not target.is_file():\n'
                        '                raise ValueError(f"Image target is not a file: {target}")\n'
                        '    out.mkdir(parents=True, exist_ok=True)\n'
                        '    labels.parent.mkdir(parents=True, exist_ok=True)\n'
                        '    # An interrupted overwrite may leave older images. Only a completed\n'
                        '    # observation file with image hashes identifies a successful new render.\n'
                        '    labels.unlink(missing_ok=True)\n'
                        '    report.unlink(missing_ok=True)\n'
                        '    started = time.perf_counter()\n'
                        '    built = build_scene(clip)\n'
                        '    scene, rig, capsules = built["scene"], built["rig"], built["capsules"]\n'
                        '    floor, cameras, scopes, actors = (built[k] for k in ("floor", "cameras", '
                        '"scopes", "actors"))\n'
                        '    calibration = {}\n'
                        '    for camera_name, (cam, size) in cameras.items():\n'
                        '        calibration[camera_name] = {\n'
                        '            "projection": "orthographic", "resolution": list(size),\n'
                        '            "ortho_scale": cam.data.ortho_scale,\n'
                        '            "matrix_world": [list(row) for row in cam.matrix_world],\n'
                        '            "sensor_fit": "HORIZONTAL", "shift": [0.0, 0.0],\n'
                        '            "pixel_aspect": [1.0, 1.0], "resolution_percentage": 100,\n'
                        '        }\n'
                        '    truth_frames = []\n'
                        '    for ordinal, frame in enumerate(selected, 1):\n'
                        '        frame_no = frame["frame"]\n'
                        '        scene.frame_set(frame_no)\n'
                        '        present = {person["id"] for person in frame["people"]}\n'
                        '        for pid, parts in actors.items():\n'
                        '            for objects in parts.values():\n'
                        '                for obj in objects:\n'
                        '                    if obj is not None:\n'
                        '                        obj.hide_render = pid not in present\n'
                        '        people_truth = []\n'
                        '        states = []\n'
                        '        for person in frame["people"]:\n'
                        '            positions, orientations = rig.forward(person["local_rotations"], '
                        'person["root_position"])\n'
                        '            surface = evaluate_surface(positions, orientations, capsules)\n'
                        '            if surface["minimum_clearance"] < -1e-7:\n'
                        '                raise ValueError(f"Ground penetration: frame {frame_no}, '
                        '{person[\'id\']}")\n'
                        '            set_actor(actors[person["id"]], positions, surface, capsules)\n'
                        '            states.append((person["id"], positions, surface))\n'
                        '            people_truth.append({\n'
                        '                "id": person["id"], "intent_label": person.get("intent_label"),\n'
                        '                "root_position": person["root_position"], "local_rotations": '
                        'person["local_rotations"],\n'
                        '                "joints_world": {joint: list(value) for joint, value in '
                        'positions.items()},\n'
                        '                "orientations_world": {joint: list(value) for joint, value in '
                        'orientations.items()},\n'
                        '                "surface_floor_clearances": surface["clearances"],\n'
                        '                "shoe_region_samples": surface["shoe_region_samples"],\n'
                        '            })\n'
                        '        bpy.context.view_layer.update()\n'
                        '        depsgraph = bpy.context.evaluated_depsgraph_get()\n'
                        '        audit = {"shoe_vertices_checked": 0, "body_primitives_checked": 0,\n'
                        '                 "max_shoe_vertex_error_m": 0.0, "max_body_transform_error_m": '
                        '0.0,\n'
                        '                 "max_shoe_clearance_error_m": 0.0}\n'
                        '        for pid, positions, surface in states:\n'
                        '            measured = audit_actor(actors[pid], positions, surface, capsules, '
                        'depsgraph)\n'
                        '            for key, value in measured.items():\n'
                        '                audit[key] = max(audit[key], value) if key.startswith("max_") else '
                        'audit[key] + value\n'
                        '        ray_geometry = build_frame_ray_index(actors, present, floor, depsgraph)\n'
                        '        truth = {"frame": frame_no, "sample_index": frame_no - 1,\n'
                        '                 "time_seconds": (frame_no - 1) / clip["fps"],\n'
                        '                 "people": people_truth, "views": {}, "geometry_audit": audit,\n'
                        '                 "surface_ray_geometry": {"object_owners": '
                        'ray_geometry["object_owners"],\n'
                        '                                          "triangle_count": '
                        'len(ray_geometry["polygons"])}}\n'
                        '        for camera_name, (cam, size) in cameras.items():\n'
                        '            scene.camera = cam\n'
                        '            scene.render.resolution_x, scene.render.resolution_y = size\n'
                        '            image_path = out / f"{camera_name}_{frame_no:04d}.png"\n'
                        '            scene.render.filepath = str(image_path)\n'
                        '            bpy.ops.render.render(write_still=True)\n'
                        '            projections = {}\n'
                        '            surface_rays = {}\n'
                        '            for person in people_truth:\n'
                        '                projected = {}\n'
                        '                rays = {}\n'
                        '                for joint, xyz in person["joints_world"].items():\n'
                        '                    uv = world_to_camera_view(scene, cam, Vector(xyz))\n'
                        '                    projected[joint] = [uv.x * size[0], (1 - uv.y) * size[1]]\n'
                        '                    rays[joint] = sample_surface_ray(ray_geometry, xyz, '
                        'calibration[camera_name], person["id"])\n'
                        '                projections[person["id"]] = projected\n'
                        '                surface_rays[person["id"]] = rays\n'
                        '            truth["views"][camera_name] = {\n'
                        '                "image": str(image_path.relative_to(ROOT)),\n'
                        '                "sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),\n'
                        '                "joints_projected_pixels": projections,\n'
                        '                "joint_surface_rays": surface_rays,\n'
                        '            }\n'
                        '        truth_frames.append(truth)\n'
                        '        print(f"RENDER_FRAME_PASS {ordinal}/{len(selected)} source_frame={frame_no} '
                        '"\n'
                        '              f"t={truth[\'time_seconds\']:.6f}s", flush=True)\n'
                        '    result = {\n'
                        '        "schema": "dancemotion.observation.v2", "fps": clip["fps"],\n'
                        '        "surface_geometry": surface_specification(rig),\n'
                        '        "source_manifest": str(source_relative),\n'
                        '        "source_sha256": hashlib.sha256(source_bytes).hexdigest(),\n'
                        '        "render_selection": {"source_frame_numbers": [f["frame"] for f in '
                        'clip["frames"]],\n'
                        '                             "rendered_frame_numbers": [f["frame"] for f in '
                        'selected]},\n'
                        '        "rig": {name: {"parent": joint.parent, "offset": list(joint.offset)}\n'
                        '                for name, joint in rig.joints.items()},\n'
                        '        "cameras": calibration, "camera_scope": scopes, "frames": truth_frames,\n'
                        '        "surface_ray_semantics": SURFACE_RAY_SEMANTICS,\n'
                        '        "render_seconds": time.perf_counter() - started,\n'
                        '        "renderer": {"blender_version": bpy.app.version_string, "engine": '
                        'scene.render.engine,\n'
                        '                     "state_update": "direct_fk_per_rendered_sample"},\n'
                        '        "annotation_semantics": "Projected joint centers; visibility and support '
                        'forces are not inferred.",\n'
                        '    }\n'
                        '    if source.read_bytes() != source_bytes:\n'
                        '        raise RuntimeError("Source changed during rendering; observations were not '
                        'committed")\n'
                        '    if len(clip["frames"]) == 1:\n'
                        '        blendfile.parent.mkdir(parents=True, exist_ok=True)\n'
                        '        scene.camera = cameras["front"][0]\n'
                        '        scene.render.resolution_x, scene.render.resolution_y = cameras["front"][1]\n'
                        '        bpy.ops.wm.save_as_mainfile(filepath=str(blendfile))\n'
                        '    write_json(labels, result)\n'
                        '    print("SCENE_RENDER_SUCCESS")\n'
                        '    print("People:", len(ids), "Frames:", len(selected), "of", '
                        'len(clip["frames"]))\n'
                        '    print("Rendered views:", len(selected) * len(cameras))\n'
                        '    print("Images:", out)\n'
                        '    print("Ground truth:", labels)\n'
                        '    print("Render seconds:", round(result["render_seconds"], 3))\n'
                        '    print("Scene:", blendfile if len(clip["frames"]) == 1 else\n'
                        '          "Not saved by capture renderer; use inspection_scene.py for a derived '
                        'playback export")\n'
                        '\n'
                        '\n'
                        'if __name__ == "__main__":\n'
                        '    main()\n',
 'src/inspection_scene.py': '"""Bake a disposable, native Blender inspection scene from canonical samples.\n'
                            '\n'
                            'Run with Blender --python-exit-code 1 --python src/inspection_scene.py -- ...\n'
                            'No rendering, ray queries, training, add-ons, handlers or embedded Python are '
                            'used.\n'
                            'The original JSON is authoritative. The .blend is a derived visual inspection\n'
                            'export, NOT a new simulation state or a source of training labels.\n'
                            '"""\n'
                            'from __future__ import annotations\n'
                            '\n'
                            'import argparse\n'
                            'import hashlib\n'
                            'import json\n'
                            'import math\n'
                            'from pathlib import Path\n'
                            'import sys\n'
                            'import time\n'
                            '\n'
                            'ROOT = Path(__file__).resolve().parents[1]\n'
                            'if str(ROOT / "src") not in sys.path:\n'
                            '    sys.path.insert(0, str(ROOT / "src"))\n'
                            '\n'
                            'from kinematics import make_dancer\n'
                            'from scene_contract import finite_vector, require_name, select_frames\n'
                            'from surface_geometry import body_capsules, evaluate_surface\n'
                            '\n'
                            'SCHEMA = "dancemotion.inspection_scene.v1"\n'
                            'INSPECTOR = "inspection_camera"\n'
                            'GEOMETRY_TOLERANCE_M = 1e-6\n'
                            '\n'
                            '\n'
                            'def plan_scene(clip: dict) -> dict:\n'
                            '    """Plan only existing, explicit samples; never invent a motion or actor '
                            'ID."""\n'
                            '    frames = select_frames(clip)\n'
                            '    ids = sorted({p["id"] for f in frames for p in f["people"]})\n'
                            '    if any(f"shoe_{pid}" == INSPECTOR for pid in ids):\n'
                            '        raise ValueError("Actor ID conflicts with the inspection camera name")\n'
                            '    camera_names = ["front", "diagonal", "feet", *(f"shoe_{pid}" for pid in '
                            'ids)]\n'
                            '    if "stage" in clip:\n'
                            '        from box_stage import validate_stage\n'
                            '        stage = validate_stage(clip["stage"])\n'
                            '        camera_names = [c["id"] for c in stage["capture_rig"]["cameras"]]\n'
                            '    return {\n'
                            '        "ids": ids, "frames": [f["frame"] for f in frames], "fps": '
                            'clip["fps"],\n'
                            '        "person_states": sum(len(f["people"]) for f in frames),\n'
                            '        "camera_names": camera_names,\n'
                            '        "presence": {pid: [f["frame"] for f in frames\n'
                            '                           if any(p["id"] == pid for p in f["people"])] for pid '
                            'in ids},\n'
                            '    }\n'
                            '\n'
                            '\n'
                            'def pose_state(rig, capsules, person):\n'
                            '    positions, orientations = rig.forward(person["local_rotations"], '
                            'person["root_position"])\n'
                            '    surface = evaluate_surface(positions, orientations, capsules)\n'
                            '    if surface["minimum_clearance"] < -1e-7:\n'
                            '        raise ValueError(f"Ground penetration: {person[\'id\']}")\n'
                            '    return positions, surface\n'
                            '\n'
                            '\n'
                            'def validate_reference(reference: dict, source_sha: str, plan: dict) -> dict:\n'
                            '    """The optional camera reference must belong to this exact canonical '
                            'clip."""\n'
                            '    if reference.get("schema") != "dancemotion.observation.v2":\n'
                            '        raise ValueError("Expected the existing observation.v2 reference")\n'
                            '    if reference.get("source_sha256") != source_sha:\n'
                            '        raise ValueError("Reference observations belong to a different source '
                            'file")\n'
                            '    cameras = reference.get("cameras")\n'
                            '    if not isinstance(cameras, dict) or set(cameras) != '
                            'set(plan["camera_names"]):\n'
                            '        raise ValueError("Reference camera set does not match the source '
                            'actors")\n'
                            '    return cameras\n'
                            '\n'
                            '\n'
                            'def flat_points(points):\n'
                            '    return [float(v) for point in points for v in point]\n'
                            '\n'
                            '\n'
                            'def signature(cam, size):\n'
                            '    """All camera settings relevant to the current fixed orthographic '
                            'fixture."""\n'
                            '    return {\n'
                            '        "resolution": list(size), "matrix_world": [list(row) for row in '
                            'cam.matrix_world],\n'
                            '        "type": cam.data.type, "ortho_scale": cam.data.ortho_scale,\n'
                            '        "lens": cam.data.lens, "sensor_fit": cam.data.sensor_fit,\n'
                            '        "sensor_width": cam.data.sensor_width, "sensor_height": '
                            'cam.data.sensor_height,\n'
                            '        "shift": [cam.data.shift_x, cam.data.shift_y],\n'
                            '        "clip": [cam.data.clip_start, cam.data.clip_end],\n'
                            '    }\n'
                            '\n'
                            '\n'
                            'def compare_camera_reference(actual, reference):\n'
                            '    worst = 0.0\n'
                            '    if set(actual) != set(reference):\n'
                            '        raise ValueError("Camera set differs from the recorded reference")\n'
                            '    for name, sig in actual.items():\n'
                            '        expected = reference[name]\n'
                            '        matrix = expected.get("matrix_world")\n'
                            '        if not isinstance(matrix, (list, tuple)) or len(matrix) != 4:\n'
                            '            raise ValueError(f"{name}: reference matrix must be 4 x 4")\n'
                            '        for row in matrix:\n'
                            '            finite_vector(row, 4, f"{name}.matrix_world row")\n'
                            '        scale = expected.get("ortho_scale")\n'
                            '        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or '
                            'not math.isfinite(scale) or scale <= 0:\n'
                            '            raise ValueError(f"{name}: invalid orthographic scale")\n'
                            '        if expected.get("projection") != "orthographic" or sig["type"] != '
                            '"ORTHO":\n'
                            '            raise ValueError(f"{name}: this reference comparison is '
                            'orthographic only")\n'
                            '        for key in ("resolution", "sensor_fit", "shift"):\n'
                            '            if sig[key] != expected.get(key):\n'
                            '                raise ValueError(f"{name}: changed {key}")\n'
                            '        if expected.get("pixel_aspect") != [1.0, 1.0] or '
                            'expected.get("resolution_percentage") != 100:\n'
                            '            raise ValueError(f"{name}: unsupported reference pixel '
                            'convention")\n'
                            '        error = max(abs(sig["ortho_scale"] - expected["ortho_scale"]),\n'
                            '                    max(abs(a-b) for ra, rb in zip(sig["matrix_world"], '
                            'expected["matrix_world"])\n'
                            '                        for a, b in zip(ra, rb)))\n'
                            '        if not math.isfinite(error) or error > 1e-6:\n'
                            '            raise ValueError(f"{name}: camera differs from reference by '
                            '{error}")\n'
                            '        worst = max(worst, error)\n'
                            '    return worst\n'
                            '\n'
                            '\n'
                            'def freeze_transform(obj):\n'
                            '    # Accidental-edit protection, not an authorization/security boundary.\n'
                            '    obj.lock_location = (True,) * 3\n'
                            '    obj.lock_rotation = (True,) * 3\n'
                            '    obj.lock_scale = (True,) * 3\n'
                            '    obj.hide_select = True\n'
                            '\n'
                            '\n'
                            'def actor_objects(parts):\n'
                            '    return [obj for group in parts.values() for obj in group if obj is not '
                            'None]\n'
                            '\n'
                            '\n'
                            'def rebind_actors(bpy, ids, capsules):\n'
                            '    actors = {}\n'
                            '    for pid in ids:\n'
                            '        parts = {}\n'
                            '        for c in capsules:\n'
                            '            prefix = f"{pid}.{c.name}"\n'
                            '            parts[c.name] = (bpy.data.objects[prefix + ".start"],\n'
                            '                            bpy.data.objects[prefix + ".end"] if c.start != '
                            'c.end else None,\n'
                            '                            bpy.data.objects[prefix + ".body"] if c.start != '
                            'c.end else None)\n'
                            '        for side in ("left", "right"):\n'
                            '            parts[f"shoe.{side}"] = (bpy.data.objects[f"{pid}.{side}.shoe"], '
                            'None, None)\n'
                            '        actors[pid] = parts\n'
                            '    return actors\n'
                            '\n'
                            '\n'
                            'def bake_samples(bpy, built, clip, plan):\n'
                            '    from render_scene import set_actor\n'
                            '    scene, rig, capsules = (built[k] for k in ("scene", "rig", "capsules"))\n'
                            '    actors = built["actors"]\n'
                            '    shoes = {(pid, side): [] for pid in plan["ids"] for side in ("left", '
                            '"right")}\n'
                            '    bounds_min, bounds_max = [math.inf]*3, [-math.inf]*3\n'
                            '    for ordinal, frame in enumerate(clip["frames"], 1):\n'
                            '        number = frame["frame"]\n'
                            '        scene.frame_set(number)\n'
                            '        present = {p["id"] for p in frame["people"]}\n'
                            '        for pid, parts in actors.items():\n'
                            '            for obj in actor_objects(parts):\n'
                            '                obj.hide_render = obj.hide_viewport = pid not in present\n'
                            '                obj.keyframe_insert(data_path="hide_render", frame=number)\n'
                            '                obj.keyframe_insert(data_path="hide_viewport", frame=number)\n'
                            '        for person in frame["people"]:\n'
                            '            pid = person["id"]\n'
                            '            positions, surface = pose_state(rig, capsules, person)\n'
                            '            set_actor(actors[pid], positions, surface, capsules)\n'
                            '            for key, group in actors[pid].items():\n'
                            '                if key.startswith("shoe."):\n'
                            '                    continue\n'
                            '                for obj in (x for x in group if x is not None):\n'
                            '                    obj.keyframe_insert(data_path="location", frame=number)\n'
                            '                    obj.keyframe_insert(data_path="scale", frame=number)\n'
                            '                    rotation = ("rotation_quaternion" if obj.rotation_mode == '
                            '"QUATERNION"\n'
                            '                                else "rotation_euler")\n'
                            '                    obj.keyframe_insert(data_path=rotation, frame=number)\n'
                            '            for side, mesh in surface["shoes"].items():\n'
                            '                shoes[(pid, side)].append((number, [tuple(v) for v in '
                            'mesh["vertices"]]))\n'
                            '            for point in positions.values():\n'
                            '                for axis in range(3):\n'
                            '                    bounds_min[axis] = min(bounds_min[axis], point[axis] - '
                            '0.15)\n'
                            '                    bounds_max[axis] = max(bounds_max[axis], point[axis] + '
                            '0.15)\n'
                            '        if ordinal == 1 or ordinal % 12 == 0 or ordinal == '
                            'len(clip["frames"]):\n'
                            '            print(f"INSPECTION_BAKE {ordinal}/{len(clip[\'frames\'])} '
                            'source_frame={number}", flush=True)\n'
                            '    # The capture renderer normally rebuilds shoe meshes per frame. Bake those\n'
                            '    # exact sampled vertices only AFTER its last update, using native absolute\n'
                            '    # shape keys. No extra shoe deformation formula, driver or callback '
                            'exists.\n'
                            '    for (pid, side), samples in shoes.items():\n'
                            '        obj = actors[pid][f"shoe.{side}"][0]\n'
                            '        if not samples:\n'
                            '            raise ValueError(f"Actor has no sampled shoe state: {pid}")\n'
                            '        obj.data.vertices.foreach_set("co", flat_points(samples[0][1]))\n'
                            '        obj.data.update()\n'
                            '        keys_and_times = []\n'
                            '        for number, vertices in samples:\n'
                            '            shape = obj.shape_key_add(name=f"sample_{number:06d}", '
                            'from_mix=False)\n'
                            '            obj.data.shape_keys.use_relative = False\n'
                            '            shape.interpolation = "KEY_LINEAR"\n'
                            '            shape.data.foreach_set("co", flat_points(vertices))\n'
                            '            keys_and_times.append((number, float(shape.frame)))\n'
                            '        times = [value for _, value in keys_and_times]\n'
                            '        if any(b <= a for a, b in zip(times, times[1:])):\n'
                            '            raise RuntimeError("Blender did not assign increasing absolute '
                            'shape-key times")\n'
                            '        keys = obj.data.shape_keys\n'
                            '        for number, value in keys_and_times:\n'
                            '            keys.eval_time = value\n'
                            '            keys.keyframe_insert(data_path="eval_time", frame=number)\n'
                            '    return bounds_min, bounds_max\n'
                            '\n'
                            '\n'
                            'def add_inspector(bpy, built, bounds):\n'
                            '    from mathutils import Vector\n'
                            '    lo, hi = bounds\n'
                            '    target = Vector([(a+b)/2 for a, b in zip(lo, hi)])\n'
                            '    radius = max(0.5, math.dist(lo, hi)/2)\n'
                            '    bpy.ops.object.camera_add()\n'
                            '    cam = bpy.context.object\n'
                            '    cam.name = INSPECTOR\n'
                            '    cam.data.type = "PERSP"\n'
                            '    cam.data.lens = 35.0\n'
                            '    cam.data.sensor_fit = "HORIZONTAL"\n'
                            '    cam.data.sensor_width = 36.0\n'
                            '    size = (1100, 750)\n'
                            '    half_angle = math.atan(36.0 * (size[1]/size[0]) / (2 * cam.data.lens))\n'
                            '    distance = 1.15 * radius / math.sin(half_angle)\n'
                            '    cam.location = target + Vector((1.0, -1.0, 0.65)).normalized() * distance\n'
                            '    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", '
                            '"Y").to_euler()\n'
                            '    cam.data.clip_start = 0.05\n'
                            '    cam.data.clip_end = max(100.0, distance + 4*radius)\n'
                            '    if built.get("stage") is not None:\n'
                            '        # A closed room needs an explicit interior inspection start, not a\n'
                            '        # truth-fitted exterior camera looking through an opaque wall.\n'
                            '        initial = built["stage"]["inspection_start"]\n'
                            '        cam.location = initial["location_m"]\n'
                            '        target = Vector(initial["target_m"])\n'
                            '        distance = (target - cam.location).length\n'
                            '        cam.rotation_euler = (target - cam.location).to_track_quat("-Z", '
                            '"Y").to_euler()\n'
                            '        cam.data.lens = initial["lens_mm"]\n'
                            '        size = tuple(built["stage"]["capture_rig"]["resolution"])\n'
                            '    cam["purpose"] = "inspection_only_not_a_capture_camera"\n'
                            '    scene = built["scene"]\n'
                            '    scene.camera = cam\n'
                            '    scene.render.resolution_x, scene.render.resolution_y = size\n'
                            '    scene.tool_settings.use_keyframe_insert_auto = False\n'
                            '    scene.render.use_lock_interface = True\n'
                            '    for other in scene.objects:\n'
                            '        if other != cam:\n'
                            '            freeze_transform(other)\n'
                            '    bpy.ops.object.select_all(action="DESELECT")\n'
                            '    cam.select_set(True)\n'
                            '    bpy.context.view_layer.objects.active = cam\n'
                            '    for screen in bpy.data.screens:\n'
                            '        for area in screen.areas:\n'
                            '            if area.type == "VIEW_3D":\n'
                            '                space = area.spaces.active\n'
                            '                space.shading.type = "SOLID"\n'
                            '                space.shading.color_type = "MATERIAL"\n'
                            '                space.overlay.show_extras = False\n'
                            '                space.lock_camera = True\n'
                            '                space.region_3d.view_perspective = "CAMERA"\n'
                            '                space.region_3d.view_camera_zoom = 0\n'
                            '                space.region_3d.view_location = target\n'
                            '                space.region_3d.view_distance = distance\n'
                            '    return cam\n'
                            '\n'
                            '\n'
                            'def verify_loaded(bpy, clip, plan, expected_cameras, source_sha):\n'
                            '    """Evaluate the reopened .blend. Never call set_actor during this '
                            'check."""\n'
                            '    from render_scene import audit_actor\n'
                            '    scene = bpy.context.scene\n'
                            '    if scene.get("dancemotion_inspection_schema") != SCHEMA or '
                            'scene.get("source_sha256") != source_sha:\n'
                            '        raise RuntimeError("Reopened file has incorrect inspection '
                            'provenance")\n'
                            '    rig = make_dancer()\n'
                            '    capsules = body_capsules(rig)\n'
                            '    actors = rebind_actors(bpy, plan["ids"], capsules)\n'
                            '    cameras = {name: (bpy.data.objects[name], spec["resolution"])\n'
                            '               for name, spec in expected_cameras.items()}\n'
                            '    inspector = bpy.data.objects[INSPECTOR]\n'
                            '    if scene.camera != inspector:\n'
                            '        raise RuntimeError("Inspection camera is not the active camera")\n'
                            '    if set(o.name for o in scene.objects if o.type == "CAMERA") != set(cameras) '
                            '| {INSPECTOR}:\n'
                            '        raise RuntimeError("Unexpected camera set in inspection export")\n'
                            '    if any(inspector.data == c.data for c, _ in cameras.values()):\n'
                            '        raise RuntimeError("Inspection camera shares a sensor data block")\n'
                            '    for obj, _ in cameras.values():\n'
                            '        if obj.animation_data or obj.data.animation_data or obj.parent or '
                            'obj.constraints:\n'
                            '            raise RuntimeError("A fixed camera has animation, constraints or a '
                            'parent")\n'
                            '    summary = {"shoe_vertices_checked": 0, "body_primitives_checked": 0,\n'
                            '               "max_shoe_vertex_error_m": 0.0, "max_body_transform_error_m": '
                            '0.0,\n'
                            '               "max_shoe_clearance_error_m": 0.0}\n'
                            '    camera_checks = visibility_checks = 0\n'
                            '    for ordinal, frame in enumerate(clip["frames"], 1):\n'
                            '        scene.frame_set(frame["frame"])\n'
                            '        bpy.context.view_layer.update()\n'
                            '        for name, (obj, size) in cameras.items():\n'
                            '            if signature(obj, size) != expected_cameras[name]:\n'
                            '                raise RuntimeError(f"Fixed camera changed at '
                            '{frame[\'frame\']}: {name}")\n'
                            '            camera_checks += 1\n'
                            '        present = {p["id"] for p in frame["people"]}\n'
                            '        for pid, parts in actors.items():\n'
                            '            for obj in actor_objects(parts):\n'
                            '                if obj.hide_render != (pid not in present) or obj.hide_viewport '
                            '!= (pid not in present):\n'
                            '                    raise RuntimeError(f"Incorrect presence of {pid} at '
                            '{frame[\'frame\']}")\n'
                            '                visibility_checks += 1\n'
                            '        depsgraph = bpy.context.evaluated_depsgraph_get()\n'
                            '        for person in frame["people"]:\n'
                            '            positions, surface = pose_state(rig, capsules, person)\n'
                            '            values = audit_actor(actors[person["id"]], positions, surface, '
                            'capsules, depsgraph)\n'
                            '            for key, value in values.items():\n'
                            '                summary[key] = max(summary[key], value) if '
                            'key.startswith("max_") else summary[key]+value\n'
                            '        if ordinal == 1 or ordinal % 12 == 0 or ordinal == '
                            'len(clip["frames"]):\n'
                            '            print(f"INSPECTION_READBACK_CHECK '
                            '{ordinal}/{len(clip[\'frames\'])}", flush=True)\n'
                            '    # Exercise the actual independent camera object at a sampled time. Moving '
                            'it\n'
                            '    # must not transform any body primitive or fixed camera. No images are '
                            'made.\n'
                            '    scene.frame_set(plan["frames"][len(plan["frames"])//2])\n'
                            '    bpy.context.view_layer.update()\n'
                            '    before = {o.name: [list(r) for r in o.matrix_world] for o in scene.objects '
                            'if o != inspector}\n'
                            '    original = inspector.matrix_world.copy()\n'
                            '    inspector.location.x += 1.0\n'
                            '    inspector.location.z += 0.5\n'
                            '    inspector.rotation_euler.z += 0.25\n'
                            '    bpy.context.view_layer.update()\n'
                            '    if inspector.matrix_world == original:\n'
                            '        raise RuntimeError("Inspection camera could not be moved")\n'
                            '    after = {o.name: [list(r) for r in o.matrix_world] for o in scene.objects '
                            'if o != inspector}\n'
                            '    if before != after:\n'
                            '        raise RuntimeError("Moving the inspector changed another scene '
                            'object")\n'
                            '    inspector.matrix_world = original\n'
                            '    scene.frame_set(plan["frames"][0])\n'
                            '    bpy.context.view_layer.update()\n'
                            '    return {"geometry_audit": summary, "fixed_camera_sample_checks": '
                            'camera_checks,\n'
                            '            "object_presence_checks": visibility_checks,\n'
                            '            "inspection_move_other_object_transforms_unchanged": True,\n'
                            '            "sample_geometry_tolerance_m": GEOMETRY_TOLERANCE_M,\n'
                            '            "verified_after_native_file_reopen": True}\n'
                            '\n'
                            '\n'
                            'README = """DANCEMOTION — INSPECTION ONLY\n'
                            '\n'
                            'This is a disposable native-animation export of the canonical JSON source.\n'
                            'No model was trained. No new capture dataset was produced.\n'
                            '\n'
                            'The extra inspection_camera is active and has its own perspective lens.\n'
                            'The original capture and diagnostic cameras retain their recorded transforms.\n'
                            'Other objects are selection/transform locked against accidental edits.\n'
                            'Those UI locks are not a security boundary.\n'
                            '\n'
                            'Move the mouse over the 3D view. Space plays/pauses; drag the timeline to '
                            'scrub.\n'
                            'In camera view, Camera to View is enabled: middle-mouse orbit,\n'
                            'Shift+middle-mouse pan, and normal zoom navigation move the inspector.\n'
                            'Numpad 0 toggles camera view. View > Navigation > Walk Navigation is '
                            'available.\n'
                            'Auto Keying is disabled: moving the inspector does not record a camera track.\n'
                            '\n'
                            'Body transforms and shoe absolute shape keys are native baked samples.\n'
                            'No add-ons, embedded executable scripts, drivers, or frame-change callbacks\n'
                            'are needed. Each source sample is checked after the .blend is reopened.\n'
                            'In-between interpolation is a preview, not new canonical motion evidence.\n'
                            '\n'
                            'Do not use this file as the capture source. Make scene changes in the '
                            'canonical\n'
                            'project; rebuild disposable previews. Saving this .blend does not edit source\n'
                            'JSON, existing PNGs, reports, or previous calibration exports.\n'
                            '"""\n'
                            '\n'
                            '\n'
                            'def main():\n'
                            '    parser = argparse.ArgumentParser(description=__doc__)\n'
                            '    parser.add_argument("source", type=Path)\n'
                            '    parser.add_argument("--reference-observations", type=Path,\n'
                            '                        help="Existing observation.v2 file for camera '
                            'comparison; never modified")\n'
                            '    parser.add_argument("--output-name", default="inspection_step30")\n'
                            '    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:] if "--" in '
                            'sys.argv else [])\n'
                            '    import bpy\n'
                            '    from render_scene import build_scene, owned_path, write_json\n'
                            '    name = require_name(args.output_name, "Output name")\n'
                            '    source = args.source.expanduser().resolve()\n'
                            '    source_relative = str(source.relative_to(ROOT))\n'
                            '    raw = source.read_bytes()\n'
                            '    source_sha = hashlib.sha256(raw).hexdigest()\n'
                            '    clip = json.loads(raw)\n'
                            '    plan = plan_scene(clip)\n'
                            '    stage_analysis = None\n'
                            '    if "stage" in clip:\n'
                            '        from box_stage import analyze_clip\n'
                            '        stage_analysis = analyze_clip(clip)\n'
                            '        if args.reference_observations:\n'
                            '            raise ValueError("Box-stage export cannot use an old orthographic '
                            'reference observation file")\n'
                            '    reference = None\n'
                            '    reference_sha = None\n'
                            '    if args.reference_observations:\n'
                            '        reference_path = args.reference_observations.expanduser().resolve()\n'
                            '        reference_path.relative_to(ROOT)\n'
                            '        reference_bytes = reference_path.read_bytes()\n'
                            '        reference_sha = hashlib.sha256(reference_bytes).hexdigest()\n'
                            '        reference = validate_reference(json.loads(reference_bytes), source_sha, '
                            'plan)\n'
                            '        del reference_bytes\n'
                            '    output = owned_path(Path("scenes") / f"{name}.blend")\n'
                            '    report = owned_path(Path("data") / f"{name}_report.json")\n'
                            '    for path in (output, report):\n'
                            '        if path.exists():\n'
                            '            raise ValueError(f"Refusing to overwrite {path}; choose another '
                            '--output-name")\n'
                            '    started = time.perf_counter()\n'
                            '    built = build_scene(clip)\n'
                            '    bpy.context.view_layer.update()\n'
                            '    fixed = {key: signature(cam, size) for key, (cam, size) in '
                            'built["cameras"].items()}\n'
                            '    camera_error = compare_camera_reference(fixed, reference) if reference is '
                            'not None else None\n'
                            '    bounds = bake_samples(bpy, built, clip, plan)\n'
                            '    add_inspector(bpy, built, bounds)\n'
                            '    scene = built["scene"]\n'
                            '    scene["dancemotion_inspection_schema"] = SCHEMA\n'
                            '    scene["source_manifest"] = source_relative\n'
                            '    scene["source_sha256"] = source_sha\n'
                            '    scene["capture_cameras_json"] = json.dumps(fixed, sort_keys=True, '
                            'allow_nan=False)\n'
                            '    scene["sample_frames_json"] = json.dumps(plan["frames"])\n'
                            '    notes = bpy.data.texts.new("INSPECTION_README.txt")\n'
                            '    notes.write(README)\n'
                            '    if stage_analysis is not None:\n'
                            '        notes.write("\\nBOX ROOM: 16 x 12 x 4 m interior, four fixed '
                            'perspective cameras.\\n"\n'
                            '                    "One neutral EEVEE lighting setup; SOLID is a navigation '
                            'preview, not its illumination.\\n"\n'
                            '                    "The inspector starts inside the closed room. Moving '
                            'outside may show opaque walls.\\n"\n'
                            '                    "Generate a new canonical scene to change count or phase '
                            'grouping. No sensor dataset was rendered.\\n")\n'
                            '    scene.frame_set(plan["frames"][0])\n'
                            '    bpy.context.view_layer.update()\n'
                            '    output.parent.mkdir(parents=True, exist_ok=True)\n'
                            '    if source.read_bytes() != raw:\n'
                            '        raise RuntimeError("Source changed during export")\n'
                            '    print("INSPECTION_SAVE_AND_REOPEN", flush=True)\n'
                            '    bpy.ops.wm.save_as_mainfile(filepath=str(output), check_existing=False)\n'
                            '    # Discard transient construction state. Verify actual native evaluation,\n'
                            '    # with file-script auto-execution explicitly disabled.\n'
                            '    del built, scene\n'
                            '    bpy.ops.wm.open_mainfile(filepath=str(output), load_ui=False, '
                            'use_scripts=False)\n'
                            '    checks = verify_loaded(bpy, clip, plan, fixed, source_sha)\n'
                            '    if stage_analysis is not None:\n'
                            '        from stage_scene import verify_stage_loaded\n'
                            '        checks["box_stage"] = {"source_analysis": stage_analysis,\n'
                            '                               "native_checks": verify_stage_loaded(bpy, '
                            'clip)}\n'
                            '        print("BOX_STAGE_NATIVE_VERIFIED", flush=True)\n'
                            '    if source.read_bytes() != raw:\n'
                            '        raise RuntimeError("Source changed during readback")\n'
                            '    result = {\n'
                            '        "schema": SCHEMA, "status": "INSPECTION_SCENE_VERIFIED",\n'
                            '        "source_manifest": source_relative, "source_sha256": source_sha,\n'
                            '        "reference_observations_sha256": reference_sha,\n'
                            '        "reference_camera_max_component_error": camera_error,\n'
                            '        "blend_file": str(output.relative_to(ROOT)),\n'
                            '        "blend_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),\n'
                            '        "source_samples": len(plan["frames"]), "fps": plan["fps"],\n'
                            '        "person_count": len(plan["ids"]), "person_states_checked": '
                            'plan["person_states"],\n'
                            '        "fixed_camera_count": len(fixed), "fixed_cameras": fixed,\n'
                            '        "inspection_camera": INSPECTOR, "blender_version": '
                            'bpy.app.version_string,\n'
                            '        **checks, "elapsed_seconds": time.perf_counter()-started,\n'
                            '        "limitations": ["Native sampled playback and geometry checks, not '
                            'trained-observer evaluation",\n'
                            '                        "No box room or scene-light variation added by this '
                            'inspection step",\n'
                            '                        "Original fixed cameras remain orthographic test '
                            'cameras",\n'
                            '                        "Inspection camera is privileged and excluded from '
                            'sensor annotations",\n'
                            '                        "Between-sample interpolation is a preview, not '
                            'canonical simulation truth",\n'
                            '                        "GUI navigation, playback smoothness and visual '
                            'acceptance require operator inspection",\n'
                            '                        "UI locks can be manually overridden; source JSON '
                            'remains authoritative"],\n'
                            '    }\n'
                            '    if stage_analysis is not None:\n'
                            '        result["limitations"] = [\n'
                            '            "Native room/playback integrity, not a trained observer or a new '
                            'capture dataset",\n'
                            '            "One neutral scene-light setup only; lighting variation and '
                            'photometric quality untested",\n'
                            '            "Fixed ideal perspective cameras; no lens distortion, calibration '
                            'recovery or capture-label export",\n'
                            '            "Existing releve only: unison or three phase groups, no locomotion '
                            'or biomechanical validity",\n'
                            '            "Inspection camera is privileged and excluded from sensor '
                            'annotations",\n'
                            '            "Between-sample interpolation is a preview, not canonical '
                            'simulation truth",\n'
                            '            "GUI playback smoothness, navigation and scene-light appearance '
                            'require operator inspection",\n'
                            '            "UI locks can be manually overridden; source JSON remains '
                            'authoritative"]\n'
                            '    write_json(report, result)\n'
                            '    print("INSPECTION_SCENE_VERIFIED", flush=True)\n'
                            '    print(f"Samples: {len(plan[\'frames\'])} | People: {len(plan[\'ids\'])} | '
                            'Fixed cameras: {len(fixed)} + 1 inspector")\n'
                            '    print("Readback geometry:", checks["geometry_audit"])\n'
                            '    print("Scene:", output)\n'
                            '    print("Report:", report)\n'
                            '    print("Open the .blend to check camera navigation and timeline playback '
                            'locally.")\n'
                            '\n'
                            '\n'
                            'if __name__ == "__main__":\n'
                            '    main()\n',
 'src/box_stage.py': '"""One explicit box-room profile and the existing anchored motion, for 1--10 people.\n'
                     '\n'
                     'This module has no Blender or learning dependency. Frames remain authoritative.\n'
                     'The named room/camera profile is intentionally bounded, not a general camera API.\n'
                     'A new profile requires new validation rather than silently refitting the cameras.\n'
                     '"""\n'
                     'from __future__ import annotations\n'
                     'import argparse\n'
                     'import copy\n'
                     'import hashlib\n'
                     'import itertools\n'
                     'import json\n'
                     'import math\n'
                     'import os\n'
                     'from pathlib import Path\n'
                     'import tempfile\n'
                     '\n'
                     'from kinematics import make_dancer\n'
                     'from make_releve_sequence import build_clip as build_releve, material_anchor_indices\n'
                     'from scene_contract import require_name, validate_scene\n'
                     'from surface_geometry import body_capsules, evaluate_surface\n'
                     '\n'
                     'ROOT = Path(__file__).resolve().parents[1]\n'
                     "PROFILE = 'dancemotion.box_stage.v1'\n"
                     'SLOTS = ((0.,-1.2),(0.,1.2),(-2.,-1.2),(-2.,1.2),(2.,-1.2),(2.,1.2),\n'
                     '         (-4.,-1.2),(-4.,1.2),(4.,-1.2),(4.,1.2))\n'
                     'TOL = 1e-8\n'
                     '\n'
                     '\n'
                     'def require(ok, message):\n'
                     '    if not ok:\n'
                     '        raise ValueError(message)\n'
                     '\n'
                     '\n'
                     'def digest(value):\n'
                     "    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),\n"
                     '                                     allow_nan=False).encode()).hexdigest()\n'
                     '\n'
                     '\n'
                     'def stage_spec():\n'
                     '    """Fresh values; no actor count or actor bounds enter this specification."""\n'
                     '    cameras = []\n'
                     "    for name, x, y in (('room_NE',7.4,5.4),('room_NW',-7.4,5.4),\n"
                     "                       ('room_SW',-7.4,-5.4),('room_SE',7.4,-5.4)):\n"
                     "        cameras.append({'id':name, 'location_m':[x,y,3.4], 'target_m':[0.,0.,1.0]})\n"
                     '    return {\n'
                     "        'schema':PROFILE,\n"
                     "        'room':{'interior_m':[16.,12.,4.], 'wall_thickness_m':0.12,\n"
                     "                'floor_top_z_m':0., 'ceiling':True},\n"
                     "        'capture_rig':{'profile':'fixed_ideal_pinhole_corners.v1',\n"
                     "            'resolution':[1280,720], 'lens_mm':20., 'sensor_width_mm':36.,\n"
                     "            'sensor_height_mm':20.25, 'sensor_fit':'HORIZONTAL',\n"
                     "            'shift':[0.,0.], 'pixel_aspect':[1.,1.], 'clip_m':[0.05,100.],\n"
                     "            'cameras':cameras},\n"
                     "        'inspection_start':{'location_m':[7.1,5.1,3.25], 'target_m':[0.,0.,1.0],\n"
                     "                            'lens_mm':20.},\n"
                     "        'lighting':{'profile':'neutral_area_lights.v1', 'engine':'BLENDER_EEVEE',\n"
                     "                    'world_strength':0.08, 'area_power_w':1000., 'area_size_m':4.,\n"
                     "                    'positions_m':[[-4.,-2.5,3.8],[-4.,2.5,3.8],\n"
                     '                                   [4.,-2.5,3.8],[4.,2.5,3.8]]},\n'
                     '    }\n'
                     '\n'
                     '\n'
                     'def validate_stage(spec):\n'
                     '    # Reject mutated/unknown profiles, including unknown nested fields. This first\n'
                     '    # stage is a named reproducible fixture; it does not advertise arbitrary rigs.\n'
                     "    require(isinstance(spec, dict), 'stage must be an object')\n"
                     '    require(digest(spec) == digest(stage_spec()),\n'
                     "            'Unsupported or modified box-stage profile; do not silently refit "
                     "cameras')\n"
                     '    return spec\n'
                     '\n'
                     '\n'
                     'def motion_spec(count, choreography):\n'
                     "    require(type(count) is int and 1 <= count <= 10, 'Dancer count must be an integer "
                     "from 1 through 10')\n"
                     "    require(choreography in ('unison','staggered'), 'Choreography must be unison or "
                     "staggered')\n"
                     "    return {'model':'existing_anchored_releve_room_layout.v1',\n"
                     "            'choreography':choreography,\n"
                     "            'provenance':'Existing procedural Step 27 motion; no human recordings or "
                     "pose weights',\n"
                     "            'instances':[{'id':f'dancer_{i+1:03d}', 'slot_xy_m':list(SLOTS[i]),\n"
                     "                          'template_index':0 if choreography == 'unison' else i%3}\n"
                     '                         for i in range(count)]}\n'
                     '\n'
                     '\n'
                     "def build_clip(count=10, choreography='staggered'):\n"
                     '    motion = motion_spec(count, choreography)\n'
                     '    base = build_releve()\n'
                     "    first = base['frames'][0]['people']\n"
                     '    frames = []\n'
                     "    for frame in base['frames']:\n"
                     '        people = []\n'
                     "        for inst in motion['instances']:\n"
                     "            index = inst['template_index']\n"
                     "            person = copy.deepcopy(frame['people'][index])\n"
                     "            person['id'] = inst['id']\n"
                     "            person['root_position'][0] += inst['slot_xy_m'][0] - "
                     "first[index]['root_position'][0]\n"
                     "            person['root_position'][1] += inst['slot_xy_m'][1]\n"
                     '            people.append(person)\n'
                     "        frames.append({'frame':frame['frame'], 'people':people})\n"
                     "    return {'schema':'dancemotion.scene.v1','fps':base['fps'], 'stage':stage_spec(),\n"
                     "            'motion':motion, 'frames':frames}\n"
                     '\n'
                     '\n'
                     'def cross(a,b):\n'
                     '    return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])\n'
                     '\n'
                     '\n'
                     'def unit(a):\n'
                     '    d = math.hypot(*a)\n'
                     "    require(d > 1e-12, 'Degenerate camera basis')\n"
                     '    return tuple(x/d for x in a)\n'
                     '\n'
                     '\n'
                     'def camera_matrix(camera):\n'
                     "    o = camera['location_m']\n"
                     "    forward = unit(tuple(t-x for t,x in zip(camera['target_m'],o)))\n"
                     '    right = unit(cross(forward,(0.,0.,1.)))\n'
                     '    up = cross(right,forward)\n'
                     '    return [[right[d],up[d],-forward[d],o[d]] for d in range(3)] + [[0.,0.,0.,1.]]\n'
                     '\n'
                     '\n'
                     'def project(point, camera, rig):\n'
                     '    """Ideal pinhole, horizontal sensor fit, square pixels, top-left coordinates.\n'
                     '\n'
                     '    Only the declared zero-shift profile is supported. No lens distortion,\n'
                     '    antialiasing, visibility, or camera calibration estimation is implied.\n'
                     '    """\n'
                     '    matrix = camera_matrix(camera)\n'
                     '    delta = [point[d]-matrix[d][3] for d in range(3)]\n'
                     '    x,y,z = [sum(matrix[d][axis]*delta[d] for d in range(3)) for axis in range(3)]\n'
                     '    depth = -z\n'
                     "    require(depth > 0, 'Point behind camera')\n"
                     "    w,h = rig['resolution']\n"
                     "    f = w*rig['lens_mm']/rig['sensor_width_mm']\n"
                     '    return (w/2 + f*x/depth, h/2 - f*y/depth, depth)\n'
                     '\n'
                     '\n'
                     'def surface_box(positions, surface, capsules):\n'
                     '    points = []\n'
                     '    for c in capsules:\n'
                     '        for joint in {c.start,c.end}:\n'
                     '            p = positions[joint]\n'
                     '            points.extend(tuple(p[d]+sign*c.radius for d in range(3)) for sign in '
                     '(-1,1))\n'
                     "    for shoe in surface['shoes'].values():\n"
                     "        points.extend(shoe['vertices'])\n"
                     '    return ([min(p[d] for p in points) for d in range(3)],\n'
                     '            [max(p[d] for p in points) for d in range(3)])\n'
                     '\n'
                     '\n'
                     'def box_corners(bounds):\n'
                     '    return itertools.product(*zip(*bounds))\n'
                     '\n'
                     '\n'
                     'def analyze_clip(clip):\n'
                     '    """Integrity checks for this bounded fixture, not learned-model evaluation."""\n'
                     '    validate_scene(clip)\n'
                     "    validate_stage(clip.get('stage'))\n"
                     "    count = len(clip['frames'][0]['people'])\n"
                     "    choreography = clip.get('motion',{}).get('choreography')\n"
                     '    expected = build_clip(count,choreography)\n'
                     "    require(clip['motion'] == expected['motion'], 'Motion instance metadata changed')\n"
                     "    require(clip['fps'] == 24 and len(clip['frames']) == 96, 'Expected 96 samples at "
                     "24 fps')\n"
                     '    rig = make_dancer(); capsules = body_capsules(rig)\n'
                     "    camera_spec = clip['stage']['capture_rig']\n"
                     '    anchors = {}\n'
                     '    minimum_floor = math.inf; drift = 0.; pair_gap = math.inf; wall_gap = math.inf\n'
                     "    margins = {c['id']:math.inf for c in camera_spec['cameras']}\n"
                     '    depth_range = [math.inf,-math.inf]\n'
                     '    comparisons = states = 0\n'
                     "    for frame, ref in zip(clip['frames'],expected['frames']):\n"
                     "        require(frame['frame'] == ref['frame'], 'Changed source sample number')\n"
                     "        actual = {p['id']:p for p in frame['people']}\n"
                     "        reference = {p['id']:p for p in ref['people']}\n"
                     "        require(set(actual) == set(reference), 'Actor identity/count changed across "
                     "samples')\n"
                     '        boxes = []\n'
                     '        for pid, p in actual.items():\n'
                     '            target = reference[pid]\n'
                     "            require(math.dist(p['root_position'],target['root_position']) < TOL, "
                     "'Changed prescribed root')\n"
                     "            require(set(p['local_rotations']) == set(target['local_rotations']), "
                     "'Changed motion joints')\n"
                     "            for name, q in p['local_rotations'].items():\n"
                     "                expected_q = target['local_rotations'][name]\n"
                     '                require(min(math.dist(q,expected_q),math.dist(q,[-x for x in '
                     'expected_q])) < TOL,\n'
                     "                        'Changed prescribed joint rotation')\n"
                     "            require(p.get('intent_label') == target.get('intent_label'), 'Changed "
                     "intent label')\n"
                     '            positions, rotations = '
                     "rig.forward(p['local_rotations'],p['root_position'])\n"
                     '            surface = evaluate_surface(positions,rotations,capsules)\n'
                     "            minimum_floor = min(minimum_floor,surface['minimum_clearance'])\n"
                     "            require(surface['minimum_clearance'] >= -TOL,'Surface penetrates the "
                     "floor')\n"
                     "            for side in ('left','right'):\n"
                     '                for name, index in material_anchor_indices().items():\n'
                     '                    key=(pid,side,name); '
                     "point=surface['shoes'][side]['vertices'][index]\n"
                     '                    if key not in anchors: anchors[key]=point\n'
                     '                    drift=max(drift,math.dist(point,anchors[key]))\n'
                     '            bounds = surface_box(positions,surface,capsules); boxes.append(bounds)\n'
                     '            lo,hi=bounds\n'
                     '            wall_gap=min(wall_gap,lo[0]+8,8-hi[0],lo[1]+6,6-hi[1],4-hi[2])\n'
                     "            for cam in camera_spec['cameras']:\n"
                     '                for point in box_corners(bounds):\n'
                     '                    u,v,depth=project(point,cam,camera_spec); '
                     "w,h=camera_spec['resolution']\n"
                     '                    margin=min(u/w,1-u/w,v/h,1-v/h)\n'
                     "                    margins[cam['id']]=min(margins[cam['id']],margin)\n"
                     "                    require(camera_spec['clip_m'][0] < depth < "
                     "camera_spec['clip_m'][1], 'Camera clipping')\n"
                     '                    depth_range=[min(depth_range[0],depth),max(depth_range[1],depth)]\n'
                     '                    comparisons += 1\n'
                     '            states += 1\n'
                     '        for a,b in itertools.combinations(boxes,2):\n'
                     '            gap=max(max(a[0][d]-b[1][d],b[0][d]-a[1][d]) for d in range(3))\n'
                     '            pair_gap=min(pair_gap,gap)\n'
                     "            require(gap >= 0.2,'Conservative actor boxes overlap or have inadequate "
                     "separation')\n"
                     "    require(wall_gap > 0.2,'Actor geometry is too close to a wall or ceiling')\n"
                     "    require(drift < TOL,'Planted material anchors moved')\n"
                     "    require(min(margins.values()) > 0.05,'Fixed room cameras do not frame the dancers "
                     "with 5% margin')\n"
                     '    return '
                     "{'status':'BOX_STAGE_SOURCE_VERIFIED','person_count':count,'source_samples':96,\n"
                     "            'person_states_checked':states,'choreography':choreography,\n"
                     "            'stage_sha256':digest(clip['stage']), "
                     "'capture_rig_sha256':digest(camera_spec),\n"
                     "            'minimum_active_surface_clearance_m':minimum_floor,\n"
                     "            'maximum_material_anchor_drift_m':drift,\n"
                     "            'minimum_actor_box_gap_m':None if count==1 else pair_gap,\n"
                     "            'minimum_wall_ceiling_gap_m':wall_gap,\n"
                     "            'minimum_normalized_camera_margin':margins, "
                     "'camera_depth_range_m':depth_range,\n"
                     "            'projected_box_corner_checks':comparisons,\n"
                     "            'limitations':['Only the inherited anchored releve motion, no locomotion "
                     "or new choreography',\n"
                     "                'Camera containment is not visibility; dancers may obstruct one "
                     "another',\n"
                     "                'No dynamics, balance, self-collision or learned-observer "
                     "assessment',\n"
                     "                'Native room, cameras, playback and GUI remain separate checks']}\n"
                     '\n'
                     '\n'
                     'def output_path(relative):\n'
                     '    p=ROOT/relative\n'
                     '    for x in (p,*p.parents):\n'
                     '        if x==ROOT: break\n'
                     "        require(not x.is_symlink(),f'Refusing symlink output: {x}')\n"
                     '    p.resolve().relative_to(ROOT)\n'
                     '    return p\n'
                     '\n'
                     '\n'
                     'def publish_json(path,value):\n'
                     '    """Create-only publication: a different run is never overwritten."""\n'
                     '    path.parent.mkdir(parents=True,exist_ok=True)\n'
                     "    fd,tmp=tempfile.mkstemp(prefix=path.name+'.',dir=path.parent)\n"
                     '    try:\n'
                     "        with os.fdopen(fd,'w') as f:\n"
                     '            '
                     "json.dump(value,f,indent=2,allow_nan=False);f.write('\\n');f.flush();os.fsync(f.fileno())\n"
                     '        os.link(tmp,path)\n'
                     '    finally:\n'
                     '        Path(tmp).unlink(missing_ok=True)\n'
                     '\n'
                     '\n'
                     'def main():\n'
                     '    parser=argparse.ArgumentParser(description=__doc__)\n'
                     "    parser.add_argument('--people',type=int,default=10)\n"
                     '    '
                     "parser.add_argument('--choreography',choices=('unison','staggered'),default='staggered')\n"
                     "    parser.add_argument('--output-name',default='box_stage_10')\n"
                     "    args=parser.parse_args(); name=require_name(args.output_name,'Output name')\n"
                     "    clip_path=output_path(Path('data')/(name+'.json'))\n"
                     "    report_path=output_path(Path('data')/(name+'_math_report.json'))\n"
                     "    require(not clip_path.exists() and not report_path.exists(),'Output exists; use "
                     "another --output-name')\n"
                     '    clip=build_clip(args.people,args.choreography);report=analyze_clip(clip)\n'
                     '    publish_json(clip_path,clip)\n'
                     "    report['source_sha256']=hashlib.sha256(clip_path.read_bytes()).hexdigest()\n"
                     '    publish_json(report_path,report)\n'
                     "    print('BOX_STAGE_SOURCE_VERIFIED',flush=True)\n"
                     "    print(f'People: {args.people} | Samples: 96 | Choreography: {args.choreography}')\n"
                     "    print('Fixed capture-rig SHA256:',report['capture_rig_sha256'])\n"
                     "    print('Minimum framing margins:',report['minimum_normalized_camera_margin'])\n"
                     "    print('Source:',clip_path);print('Math report:',report_path)\n"
                     "    print('No rendering, native playback or model training performed.')\n"
                     '\n'
                     "if __name__=='__main__': main()\n",
 'src/stage_scene.py': '"""Blender adapter for the explicit box-stage environment.\n'
                       '\n'
                       'No motion law, actor rig, shoe deformation or second animation path lives here.\n'
                       'Actors and native playback continue through render_scene and inspection_scene.\n'
                       'This step does not export perspective sensor annotations or surface rays.\n'
                       '"""\n'
                       'from __future__ import annotations\n'
                       'import itertools\n'
                       'import math\n'
                       '\n'
                       'from box_stage import camera_matrix, project, validate_stage\n'
                       '\n'
                       '\n'
                       'def room_objects(spec):\n'
                       "    w,d,h=spec['room']['interior_m'];t=spec['room']['wall_thickness_m']\n"
                       '    return {\n'
                       "        'Ground':((0,0,-t/2),(w+2*t,d+2*t,t),'floor'),\n"
                       "        'Room.WallEast':((w/2+t/2,0,h/2),(t,d+2*t,h),'wall'),\n"
                       "        'Room.WallWest':((-w/2-t/2,0,h/2),(t,d+2*t,h),'wall'),\n"
                       "        'Room.WallNorth':((0,d/2+t/2,h/2),(w,t,h),'wall'),\n"
                       "        'Room.WallSouth':((0,-d/2-t/2,h/2),(w,t,h),'wall'),\n"
                       "        'Room.Ceiling':((0,0,h+t/2),(w+2*t,d+2*t,t),'ceiling'),\n"
                       '    }\n'
                       '\n'
                       '\n'
                       'def build_environment(bpy, scene, spec, colors, ids):\n'
                       '    from mathutils import Vector\n'
                       '    from render_scene import material\n'
                       '    validate_stage(spec)\n'
                       '    # SOLID viewport remains an inexpensive inspection mode. EEVEE is configured\n'
                       '    # for the native scene so optional Rendered view uses these actual lights.\n'
                       "    scene.render.engine=spec['lighting']['engine']\n"
                       "    colors['floor']=material('RoomFloor',(0.24,0.20,0.16))\n"
                       "    colors['wall']=material('RoomWalls',(0.65,0.68,0.72))\n"
                       "    colors['ceiling']=material('RoomCeiling',(0.8,0.8,0.8))\n"
                       '    for mat in colors.values():\n'
                       '        mat.use_nodes=True\n'
                       '        nodes=mat.node_tree.nodes\n'
                       "        shader=next((n for n in nodes if n.type=='BSDF_PRINCIPLED'),None)\n"
                       "        if shader is None: raise RuntimeError('Expected Principled shader in new "
                       "material')\n"
                       "        shader.inputs['Base Color'].default_value=mat.diffuse_color\n"
                       "        shader.inputs['Roughness'].default_value=0.75\n"
                       '    for name,(center,size,kind) in room_objects(spec).items():\n'
                       '        bpy.ops.mesh.primitive_cube_add(size=1,location=center)\n'
                       '        obj=bpy.context.object;obj.name=name;obj.scale=size\n'
                       "        obj.data.materials.append(colors[kind]);obj['purpose']='fixed_room_surface'\n"
                       "    lighting=spec['lighting']\n"
                       "    world=bpy.data.worlds.new('RoomWorld');scene.world=world;world.use_nodes=True\n"
                       "    background=next(n for n in world.node_tree.nodes if n.type=='BACKGROUND')\n"
                       "    background.inputs['Color'].default_value=(1.,1.,1.,1.)\n"
                       "    background.inputs['Strength'].default_value=lighting['world_strength']\n"
                       "    for index,pos in enumerate(lighting['positions_m'],1):\n"
                       "        name=f'Room.Light{index:02d}'\n"
                       "        data=bpy.data.lights.new(name,'AREA');data.energy=lighting['area_power_w']\n"
                       "        data.shape='DISK';data.size=lighting['area_size_m'];data.color=(1.,1.,1.)\n"
                       '        light=bpy.data.objects.new(name,data);scene.collection.objects.link(light)\n'
                       '        light.location=pos;light.rotation_euler=(0.,0.,0.)\n'
                       "        light['purpose']='fixed_room_light'\n"
                       "    rig=spec['capture_rig'];cameras={};scopes={}\n"
                       "    for setting in rig['cameras']:\n"
                       "        name=setting['id'];data=bpy.data.cameras.new(name)\n"
                       '        cam=bpy.data.objects.new(name,data);scene.collection.objects.link(cam)\n'
                       "        cam.location=setting['location_m']\n"
                       '        '
                       "cam.rotation_euler=(Vector(setting['target_m'])-cam.location).to_track_quat('-Z','Y').to_euler()\n"
                       '        '
                       "data.type='PERSP';data.lens=rig['lens_mm'];data.sensor_fit=rig['sensor_fit']\n"
                       '        '
                       "data.sensor_width=rig['sensor_width_mm'];data.sensor_height=rig['sensor_height_mm']\n"
                       '        '
                       "data.shift_x,data.shift_y=rig['shift'];data.clip_start,data.clip_end=rig['clip_m']\n"
                       "        data.dof.use_dof=False;cam['purpose']='fixed_recording_camera'\n"
                       "        cameras[name]=(cam,tuple(rig['resolution']))\n"
                       "        scopes[name]={'purpose':'scene','target_ids':ids,'coverage':'body'}\n"
                       "    return bpy.data.objects['Ground'],cameras,scopes\n"
                       '\n'
                       '\n'
                       'def _close(a,b,tol=2e-6):\n'
                       '    return math.isfinite(float(a)) and abs(float(a)-float(b)) <= tol\n'
                       '\n'
                       '\n'
                       'def _static(obj):\n'
                       '    if obj.animation_data or obj.parent or obj.constraints or obj.modifiers:\n'
                       "        raise RuntimeError(f'Fixed room object changed behavior: {obj.name}')\n"
                       '\n'
                       '\n'
                       'def verify_stage_loaded(bpy,clip):\n'
                       '    """Read evaluated saved objects; never reset a body or camera from truth."""\n'
                       '    from bpy_extras.object_utils import world_to_camera_view\n'
                       '    from mathutils import Vector\n'
                       '    from kinematics import make_dancer\n'
                       '    '
                       "spec=validate_stage(clip['stage']);scene=bpy.context.scene;rig=spec['capture_rig']\n"
                       "    if scene.render.engine!=spec['lighting']['engine']:\n"
                       "        raise RuntimeError('Room rendering engine changed')\n"
                       '    shell_checks=0\n'
                       '    for name,(center,size,kind) in room_objects(spec).items():\n'
                       '        obj=bpy.data.objects.get(name)\n'
                       "        if obj is None or obj.type!='MESH':raise RuntimeError(f'Missing room "
                       "surface: {name}')\n"
                       '        _static(obj)\n'
                       "        if len(obj.data.vertices)!=8:raise RuntimeError(f'Changed room mesh: "
                       "{name}')\n"
                       '        points=[obj.matrix_world@v.co for v in obj.data.vertices]\n'
                       '        actual=[tuple(min(p[a] for p in points) for a in range(3)),\n'
                       '                tuple(max(p[a] for p in points) for a in range(3))]\n'
                       '        expected=[[center[a]-size[a]/2 for a in range(3)],\n'
                       '                  [center[a]+size[a]/2 for a in range(3)]]\n'
                       '        if any(not _close(a,b) for ra,rb in zip(actual,expected) for a,b in '
                       'zip(ra,rb)):\n'
                       "            raise RuntimeError(f'Changed room bounds: {name}')\n"
                       '        shell_checks+=1\n'
                       "    lights=[o for o in scene.objects if o.type=='LIGHT']\n"
                       "    if len(lights)!=4:raise RuntimeError('Expected exactly four fixed room lights')\n"
                       "    for i,pos in enumerate(spec['lighting']['positions_m'],1):\n"
                       "        obj=bpy.data.objects[f'Room.Light{i:02d}'];_static(obj)\n"
                       '        data=obj.data\n'
                       "        if data.animation_data or data.type!='AREA' or data.shape!='DISK':\n"
                       "            raise RuntimeError('Room light has changed type/animation')\n"
                       '        if any(not _close(a,b) for a,b in zip(obj.location,pos)) or any(abs(a)>1e-8 '
                       'for a in obj.rotation_euler):\n'
                       "            raise RuntimeError('Room light placement changed')\n"
                       "        if not _close(data.energy,spec['lighting']['area_power_w']) or not "
                       "_close(data.size,spec['lighting']['area_size_m']):\n"
                       "            raise RuntimeError('Room light energy/size changed')\n"
                       "        if any(not _close(a,1) for a in data.color):raise RuntimeError('Room light "
                       "color changed')\n"
                       "    if not scene.world or not scene.world.use_nodes:raise RuntimeError('Missing room "
                       "world')\n"
                       "    bg=next(n for n in scene.world.node_tree.nodes if n.type=='BACKGROUND')\n"
                       '    if not '
                       "_close(bg.inputs['Strength'].default_value,spec['lighting']['world_strength']):\n"
                       "        raise RuntimeError('World illumination changed')\n"
                       '    camera_error=0.\n'
                       "    for cs in rig['cameras']:\n"
                       "        cam=bpy.data.objects[cs['id']];data=cam.data\n"
                       "        if data.type!='PERSP' or data.sensor_fit!='HORIZONTAL' or data.dof.use_dof:\n"
                       "            raise RuntimeError('Camera does not use the ideal pinhole profile')\n"
                       '        expected=camera_matrix(cs)\n'
                       '        error=max(abs(a-b) for ar,br in zip(cam.matrix_world,expected) for a,b in '
                       'zip(ar,br))\n'
                       '        camera_error=max(camera_error,error)\n'
                       "        if error>2e-6:raise RuntimeError('Room camera is not at its specified "
                       "pose')\n"
                       '        for actual,wanted in '
                       "((data.lens,rig['lens_mm']),(data.sensor_width,rig['sensor_width_mm']),\n"
                       '                '
                       "(data.sensor_height,rig['sensor_height_mm']),(data.shift_x,0.),(data.shift_y,0.),\n"
                       '                '
                       "(data.clip_start,rig['clip_m'][0]),(data.clip_end,rig['clip_m'][1])):\n"
                       "            if not _close(actual,wanted):raise RuntimeError('Room camera intrinsics "
                       "changed')\n"
                       '    # The exporter uses an inspector-specific render size. Temporarily select the\n'
                       '    # declared sensor resolution for this projection audit, then restore it.\n'
                       '    old=(scene.render.resolution_x,scene.render.resolution_y,scene.frame_current)\n'
                       "    scene.render.resolution_x,scene.render.resolution_y=rig['resolution']\n"
                       "    w,h=rig['resolution'];body=make_dancer();max_error=0.;count=0\n"
                       '    try:\n'
                       "        for ordinal,frame in enumerate(clip['frames'],1):\n"
                       "            scene.frame_set(frame['frame']);bpy.context.view_layer.update()\n"
                       "            for person in frame['people']:\n"
                       '                '
                       "points,_=body.forward(person['local_rotations'],person['root_position'])\n"
                       "                for cs in rig['cameras']:\n"
                       "                    cam=bpy.data.objects[cs['id']]\n"
                       '                    for point in points.values():\n'
                       '                        u,v,depth=project(point,cs,rig)\n'
                       '                        native=world_to_camera_view(scene,cam,Vector(point))\n'
                       '                        error=math.hypot(u-native.x*w,v-(1-native.y)*h)\n'
                       '                        if not math.isfinite(error) or error>0.002:\n'
                       "                            raise RuntimeError(f'Perspective projection differs by "
                       "{error} px')\n"
                       '                        max_error=max(max_error,error);count+=1\n'
                       "            if ordinal==1 or ordinal%12==0 or ordinal==len(clip['frames']):\n"
                       "                print(f'BOX_STAGE_CAMERA_CHECK "
                       '{ordinal}/{len(clip["frames"])}\',flush=True)\n'
                       '    finally:\n'
                       '        scene.render.resolution_x,scene.render.resolution_y=old[:2]\n'
                       '        scene.frame_set(old[2]);bpy.context.view_layer.update()\n'
                       '    return '
                       "{'status':'BOX_STAGE_NATIVE_VERIFIED','room_surfaces_checked':shell_checks,\n"
                       '            '
                       "'room_lights_checked':4,'maximum_camera_pose_component_error':camera_error,\n"
                       '            '
                       "'perspective_projection_checks':count,'maximum_projection_error_px':max_error,\n"
                       "            'projection_tolerance_px':0.002,\n"
                       "            'limitations':['Native geometry/settings checked, not a rendered "
                       "illumination experiment',\n"
                       "                           'No perspective capture labels or training samples "
                       "exported']}\n",
 'tests/test_box_stage.py': '"""Pure stage contracts. Passing these does NOT establish native Blender '
                            'behavior."""\n'
                            'import ast\n'
                            'import copy\n'
                            'import math\n'
                            'from pathlib import Path\n'
                            'import sys\n'
                            'import tempfile\n'
                            'import unittest\n'
                            '\n'
                            'ROOT=Path(__file__).resolve().parents[1]\n'
                            "sys.path.insert(0,str(ROOT/'src'))\n"
                            'import box_stage as s\n'
                            'from inspection_scene import plan_scene\n'
                            'from stage_scene import room_objects\n'
                            '\n'
                            'class StageTests(unittest.TestCase):\n'
                            '    @classmethod\n'
                            '    def setUpClass(cls):\n'
                            '        cls.clip=s.build_clip(10)\n'
                            '\n'
                            '    def test_all_counts_and_both_phase_arrangements(self):\n'
                            '        # Full 96-sample source geometry for all 20 combinations, not a '
                            'fixture\n'
                            '        # with missing actors/frames or a sparse substitute for the real '
                            'count.\n'
                            '        camera_hashes=set()\n'
                            "        for mode in ('unison','staggered'):\n"
                            '            for count in range(1,11):\n'
                            '                with self.subTest(mode=mode,count=count):\n'
                            '                    clip=s.build_clip(count,mode);r=s.analyze_clip(clip)\n'
                            "                    self.assertEqual(r['person_states_checked'],96*count)\n"
                            '                    '
                            "self.assertEqual(r['projected_box_corner_checks'],96*count*8*4)\n"
                            '                    '
                            "self.assertLess(r['maximum_material_anchor_drift_m'],1e-12)\n"
                            '                    '
                            "self.assertGreater(min(r['minimum_normalized_camera_margin'].values()),0.08)\n"
                            "                    camera_hashes.add(r['capture_rig_sha256'])\n"
                            '        self.assertEqual(len(camera_hashes),1)\n'
                            '\n'
                            '    def test_counts_outside_domain_rejected(self):\n'
                            "        for n in (0,-1,11,True,1.0,'3',None):\n"
                            '            with '
                            'self.subTest(n=n),self.assertRaises(ValueError):s.build_clip(n)\n'
                            '\n'
                            '    def test_unknown_choreography_rejected(self):\n'
                            "        with self.assertRaises(ValueError):s.build_clip(3,'random')\n"
                            '\n'
                            '    def test_no_shared_mutable_spec(self):\n'
                            "        a=s.stage_spec();a['room']['interior_m'][0]=100\n"
                            "        self.assertEqual(s.stage_spec()['room']['interior_m'],[16.,12.,4.])\n"
                            '\n'
                            '    def test_generation_deterministic(self):\n'
                            '        self.assertEqual(s.build_clip(10),s.build_clip(10))\n'
                            '\n'
                            '    def test_fewer_people_do_not_move_remaining_actors(self):\n'
                            '        a=s.build_clip(1);b=self.clip\n'
                            "        for f,g in zip(a['frames'],b['frames']):\n"
                            "            self.assertEqual(f['people'][0],g['people'][0])\n"
                            '\n'
                            '    def test_unison_is_same_local_motion_not_same_world_position(self):\n'
                            "        c=s.build_clip(10,'unison')\n"
                            "        for f in c['frames']:\n"
                            "            p=f['people'][0]\n"
                            "            self.assertTrue(all(x['local_rotations']==p['local_rotations'] for "
                            "x in f['people']))\n"
                            "            self.assertEqual(len({tuple(x['root_position']) for x in "
                            "f['people']}),10)\n"
                            '\n'
                            '    def test_staggered_contains_three_phase_groups(self):\n'
                            "        f=self.clip['frames'][25]\n"
                            "        self.assertEqual(len({s.digest(p['local_rotations']) for p in "
                            "f['people']}),3)\n"
                            '\n'
                            '    def test_inspection_plan_uses_exactly_four_room_cameras(self):\n'
                            '        for n in (1,3,10):\n'
                            '            p=plan_scene(s.build_clip(n))\n'
                            '            '
                            "self.assertEqual(p['camera_names'],['room_NE','room_NW','room_SW','room_SE'])\n"
                            "            self.assertNotIn('inspection_camera',p['camera_names'])\n"
                            "            self.assertFalse(any(x.startswith('shoe_') for x in "
                            "p['camera_names']))\n"
                            '\n'
                            '    def test_source_analysis_does_not_mutate(self):\n'
                            '        '
                            'c=s.build_clip(1);before=copy.deepcopy(c);s.analyze_clip(c);self.assertEqual(c,before)\n'
                            '\n'
                            '    def test_corrupted_root_rejected(self):\n'
                            '        '
                            "c=s.build_clip(1);c['frames'][1]['people'][0]['root_position'][2]-=0.01\n"
                            '        with self.assertRaises(ValueError):s.analyze_clip(c)\n'
                            '\n'
                            '    def test_corrupted_rotation_rejected(self):\n'
                            '        '
                            "c=s.build_clip(1);c['frames'][1]['people'][0]['local_rotations']['left_ankle']=[0,1,0,0]\n"
                            '        with self.assertRaises(ValueError):s.analyze_clip(c)\n'
                            '\n'
                            '    def test_quaternion_sign_equivalence_and_person_order(self):\n'
                            '        c=s.build_clip(2)\n'
                            "        for frame in c['frames']:\n"
                            "            frame['people'].reverse()\n"
                            "            for p in frame['people']:\n"
                            "                p['local_rotations']={k:[-v for v in q] for k,q in "
                            "p['local_rotations'].items()}\n"
                            "        self.assertEqual(s.analyze_clip(c)['person_count'],2)\n"
                            '\n'
                            '    def test_missing_frame_rejected(self):\n'
                            "        c=s.build_clip(1);c['frames'].pop()\n"
                            '        with self.assertRaises(ValueError):s.analyze_clip(c)\n'
                            '\n'
                            '    def test_missing_actor_rejected(self):\n'
                            "        c=s.build_clip(2);c['frames'][5]['people'].pop()\n"
                            '        with self.assertRaises(ValueError):s.analyze_clip(c)\n'
                            '\n'
                            '    def test_actor_swap_metadata_rejected(self):\n'
                            "        c=s.build_clip(1);c['motion']['instances'][0]['slot_xy_m']=[5,0]\n"
                            '        with self.assertRaises(ValueError):s.analyze_clip(c)\n'
                            '\n'
                            '    def test_nonfinite_input_rejected(self):\n'
                            '        '
                            "c=s.build_clip(1);c['frames'][3]['people'][0]['root_position'][0]=math.nan\n"
                            '        with self.assertRaises(ValueError):s.analyze_clip(c)\n'
                            '\n'
                            '    def test_changed_clock_rejected(self):\n'
                            "        c=s.build_clip(1);c['fps']=25\n"
                            '        with self.assertRaises(ValueError):s.analyze_clip(c)\n'
                            '\n'
                            '    def test_room_changes_require_new_profile(self):\n'
                            "        a=s.stage_spec();a['room']['interior_m'][0]=20.\n"
                            '        with self.assertRaises(ValueError):s.validate_stage(a)\n'
                            '\n'
                            '    def test_camera_refit_rejected(self):\n'
                            "        a=s.stage_spec();a['capture_rig']['cameras'][0]['location_m'][0]+=0.01\n"
                            '        with self.assertRaises(ValueError):s.validate_stage(a)\n'
                            '\n'
                            '    def test_changed_intrinsics_rejected(self):\n'
                            '        for key,value in '
                            "(('lens_mm',30),('resolution',[800,600]),('shift',[.1,0]),('pixel_aspect',[1,2])):\n"
                            "            a=s.stage_spec();a['capture_rig'][key]=value\n"
                            '            with '
                            'self.subTest(key=key),self.assertRaises(ValueError):s.validate_stage(a)\n'
                            '\n'
                            '    def test_unknown_field_not_ignored(self):\n'
                            "        a=s.stage_spec();a['lighting']['randomize']=True\n"
                            '        with self.assertRaises(ValueError):s.validate_stage(a)\n'
                            '\n'
                            '    def test_nonfinite_profile_rejected(self):\n'
                            "        a=s.stage_spec();a['capture_rig']['lens_mm']=float('nan')\n"
                            '        with self.assertRaises(ValueError):s.validate_stage(a)\n'
                            '\n'
                            '    def test_camera_matrix_orthonormal_and_points_at_target(self):\n'
                            "        spec=s.stage_spec();rig=spec['capture_rig']\n"
                            "        for c in rig['cameras']:\n"
                            '            m=s.camera_matrix(c)\n'
                            '            for i in range(3):\n'
                            '                for j in range(3):\n'
                            '                    self.assertAlmostEqual(sum(m[d][i]*m[d][j] for d in '
                            'range(3)),float(i==j))\n'
                            "            u,v,depth=s.project(c['target_m'],c,rig)\n"
                            '            self.assertAlmostEqual(u,640);self.assertAlmostEqual(v,360)\n'
                            '            self.assertGreater(depth,0)\n'
                            '\n'
                            '    def test_pinhole_scale_and_top_left_convention(self):\n'
                            "        rig=s.stage_spec()['capture_rig'];c={'location_m':[0,0,1], "
                            "'target_m':[0,1,1]}\n"
                            '        u,v,d=s.project((1,10,2),c,rig)\n'
                            '        f=1280*20/36\n'
                            '        '
                            'self.assertAlmostEqual(u,640+f/10);self.assertAlmostEqual(v,360-f/10);self.assertEqual(d,10)\n'
                            '        with self.assertRaises(ValueError):s.project((0,-1,1),c,rig)\n'
                            '\n'
                            '    def test_room_has_four_opaque_walls_floor_and_ceiling(self):\n'
                            '        objects=room_objects(s.stage_spec())\n'
                            '        self.assertEqual(len(objects),6)\n'
                            "        floor,size,_=objects['Ground']\n"
                            '        self.assertAlmostEqual(floor[2]+size[2]/2,0)\n'
                            "        ceiling,size,_=objects['Room.Ceiling']\n"
                            '        self.assertAlmostEqual(ceiling[2]-size[2]/2,4)\n'
                            "        wall,size,_=objects['Room.WallEast']\n"
                            '        self.assertAlmostEqual(wall[0]-size[0]/2,8)\n'
                            "        wall,size,_=objects['Room.WallNorth']\n"
                            '        self.assertAlmostEqual(wall[1]-size[1]/2,6)\n'
                            '\n'
                            '    def test_inspector_start_is_inside_room(self):\n'
                            "        spec=s.stage_spec();x,y,z=spec['inspection_start']['location_m']\n"
                            '        self.assertTrue(-8<x<8 and -6<y<6 and 0<z<4)\n'
                            '\n'
                            '    def test_publication_refuses_overwrite(self):\n'
                            '        with tempfile.TemporaryDirectory() as td:\n'
                            '            '
                            "p=Path(td)/'source.json';s.publish_json(p,{'original':1});before=p.read_bytes()\n"
                            '            with '
                            "self.assertRaises(FileExistsError):s.publish_json(p,{'changed':2})\n"
                            '            self.assertEqual(p.read_bytes(),before)\n'
                            '\n'
                            '    def test_output_paths_reject_symlinks(self):\n'
                            '        with tempfile.TemporaryDirectory() as td:\n'
                            '            old=s.ROOT;s.ROOT=Path(td)\n'
                            '            try:\n'
                            "                (s.ROOT/'data').symlink_to('/tmp',target_is_directory=True)\n"
                            '                with '
                            "self.assertRaises(ValueError):s.output_path(Path('data')/'example.json')\n"
                            '            finally:s.ROOT=old\n'
                            '\n'
                            '    def test_perspective_capture_cannot_enter_orthographic_exporter(self):\n'
                            "        tree=ast.parse((ROOT/'src/render_scene.py').read_text())\n"
                            '        main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and '
                            "n.name=='main')\n"
                            '        body=main.body\n'
                            '        guard=next(i for i,n in enumerate(body) if isinstance(n,ast.If)\n'
                            '                   and \'"stage"\' in '
                            "ast.get_source_segment((ROOT/'src/render_scene.py').read_text(),n.test))\n"
                            '        self.assertTrue(any(isinstance(n,ast.Raise) for n in '
                            'ast.walk(body[guard])))\n'
                            '        # The refusal occurs before any output directories are created.\n'
                            '        writes=[i for i,n in enumerate(body) if any(isinstance(x,ast.Attribute) '
                            "and x.attr in ('mkdir','unlink') for x in ast.walk(n))]\n"
                            '        self.assertTrue(all(guard<i for i in writes))\n'
                            '\n'
                            '    def test_stage_adapter_has_no_duplicate_motion_or_runtime_scripts(self):\n'
                            "        text=(ROOT/'src/stage_scene.py').read_text()\n"
                            "        for forbidden in ('def set_actor','def make_actor','def "
                            "bake_samples','shape_key_add(',\n"
                            "                          'keyframe_insert(', 'frame_change_post', "
                            "'driver_add(', 'import torch'):\n"
                            '            self.assertNotIn(forbidden,text)\n'
                            '\n'
                            "if __name__=='__main__':unittest.main()\n",
 'docs/step31_box_stage.md': '# DanceMotion Step 31 — a bounded box-room stage\n'
                             '\n'
                             '## What this update is for\n'
                             '\n'
                             'Build a navigable, sampled animated box-room export containing 1 through 10\n'
                             'instances of the existing dancer. The recording rig is defined once for the\n'
                             'maximum layout, not fitted to the selected actor count. The inspector is '
                             'separate.\n'
                             'There is no training, learned-model evaluation, dataset-sufficiency claim, or\n'
                             'new dance repertoire in this step.\n'
                             '\n'
                             'The full room is 16 x 12 x 4 metres internally: floor, four opaque walls and '
                             'a\n'
                             'ceiling. The dimension choice is an initial named fixture, not a user '
                             'requirement.\n'
                             'The ten positions occupy five columns and two rows. Counts use a stable '
                             'prefix\n'
                             'of center-out positions; adding dancers does not relocate existing IDs.\n'
                             '\n'
                             '`--people` accepts the integers 1 through 10. `--choreography unison` gives '
                             'all\n'
                             'actors the same existing releve phase; `staggered` uses the three existing '
                             'phase\n'
                             'groups cyclically. It does NOT generate ten independent choreographies.\n'
                             'No coaches, spectators, entry/exit, locomotion, camera movement in '
                             'recordings,\n'
                             'corrupted frames, or unsynchronized streams are introduced.\n'
                             '\n'
                             '## Architecture and the camera change\n'
                             '\n'
                             'The source is the existing `dancemotion.scene.v1` canonical per-frame state,\n'
                             'with an explicit `stage` field containing a named box-room profile. The same\n'
                             '`render_scene.build_scene`, `make_actor`, `set_actor`, '
                             '`inspection_scene.bake_samples`\n'
                             'and `verify_loaded` functions construct, animate and check the bodies and '
                             'shoes.\n'
                             '`stage_scene.py` owns only the environment adapter and room-specific native '
                             'checks;\n'
                             'it does not implement another body or animation model.\n'
                             '\n'
                             'The old six-camera test scene is preserved as a regression fixture. Existing\n'
                             'files, renders, reports and `.blend` outputs are not overwritten. The NEW '
                             'room\n'
                             'uses FOUR identical ideal perspective cameras at fixed interior corners:\n'
                             '20 mm lens, 36 mm sensor width, horizontal sensor fit, 1280 x 720 '
                             'square-pixel\n'
                             'images, zero shift, 0.05--100 m clipping. All four share the same intrinsics;\n'
                             'their fixed locations/orientations differ. Those specifications are identical\n'
                             'for every supported count and phase arrangement. No per-actor recording '
                             'cameras\n'
                             'or truth-fitted crops are created in this room.\n'
                             '\n'
                             'This is a deliberate new camera profile, not an unnoticed migration of the '
                             'old\n'
                             'orthographic calibration. The original capture command cannot yet emit this\n'
                             "profile's observations or room-surface rays. It rejects room scenes BEFORE\n"
                             'creating output files. Use the inspection exporter for this step. Supporting\n'
                             'perspective capture and room-aware surface annotation is a later bounded '
                             'task;\n'
                             'do not bypass the guard or feed perspective cameras to the old lifting '
                             'solver.\n'
                             '\n'
                             'This version supports the named profile, not arbitrary hand-edited room/lens\n'
                             'values. A modified profile is rejected, rather than accepted without '
                             'appropriate\n'
                             'framing, containment, or camera checks. Actor count and phase arrangement are '
                             'the\n'
                             'intentionally supported controls.\n'
                             '\n'
                             '## Lighting and viewing\n'
                             '\n'
                             'The room includes a single neutral four-area-light setup and a node-based '
                             'world,\n'
                             'with EEVEE as its rendering engine. Body and room materials have explicit '
                             'shader\n'
                             'base colors. It is NOT a validated illumination-variation dataset.\n'
                             '\n'
                             'The GUI opens in SOLID shading for inexpensive navigation. Solid shading is '
                             'an\n'
                             "inspection preview, not the room's scene-light illumination. Rendered shading "
                             'can\n'
                             'be selected for a local preview of the configured lights. No lighting-image '
                             'test\n'
                             'or photometric realism is claimed by the current geometry checks.\n'
                             '\n'
                             'The inspector starts inside the closed room, looking toward the dancers, '
                             'using\n'
                             'its own lens datablock. You can move it independently. Going through an '
                             'opaque\n'
                             'wall may show its exterior: walls are not hidden only for the inspector. The\n'
                             'viewport controls and timeline remain those used in Step 30. UI locks protect\n'
                             'fixed objects from accidental editing but are not an authorization boundary.\n'
                             '\n'
                             '## Install and generate the ten-person checkpoint\n'
                             '\n'
                             'Save the updater as `~/Downloads/dancemotion_step31_box_stage.py`.\n'
                             'From `~/Projects/DanceMotion`:\n'
                             '\n'
                             '```bash\n'
                             'python3 ~/Downloads/dancemotion_step31_box_stage.py --apply\n'
                             'python3 src/box_stage.py --people 10 --choreography staggered --output-name '
                             'box_stage_10\n'
                             '\n'
                             'blender --factory-startup -b -t 2 --python-exit-code 1 \\\n'
                             '  --python src/inspection_scene.py -- \\\n'
                             '  data/box_stage_10.json --output-name box_stage_10_inspection\n'
                             '```\n'
                             '\n'
                             'Do not pass `--reference-observations` for the new room. The old observation '
                             'file\n'
                             'belongs to a different scene and a different camera model.\n'
                             '\n'
                             'Expected markers, only if the corresponding checks actually pass:\n'
                             '\n'
                             '```text\n'
                             'STEP31_BOX_STAGE_INSTALLED\n'
                             'BOX_STAGE_SOURCE_VERIFIED\n'
                             'BOX_STAGE_NATIVE_VERIFIED\n'
                             'INSPECTION_SCENE_VERIFIED\n'
                             '```\n'
                             '\n'
                             'Open the export:\n'
                             '\n'
                             '```bash\n'
                             'blender scenes/box_stage_10_inspection.blend\n'
                             '```\n'
                             '\n'
                             'Other counts/phase arrangements use the same path and a fresh name, for '
                             'example:\n'
                             '\n'
                             '```bash\n'
                             'python3 src/box_stage.py --people 1 --choreography unison --output-name '
                             'box_stage_1\n'
                             'blender --factory-startup -b -t 2 --python-exit-code 1 \\\n'
                             '  --python src/inspection_scene.py -- \\\n'
                             '  data/box_stage_1.json --output-name box_stage_1_inspection\n'
                             '```\n'
                             '\n'
                             'Generated outputs refuse occupied names. A failed export can leave a `.blend`\n'
                             'without a verified report. Keep that evidence and use a new output name for a\n'
                             "retry; a file's mere existence is not acceptance. No concurrent edits/exports\n"
                             'with the same output name should occur.\n'
                             '\n'
                             '## What changes\n'
                             '\n'
                             'Backed-up replacements: `src/render_scene.py`, `src/inspection_scene.py`.\n'
                             'Additions: `src/box_stage.py`, `src/stage_scene.py`, '
                             '`tests/test_box_stage.py`,\n'
                             '`docs/step31_box_stage.md`.\n'
                             '\n'
                             'The guarded updater checks the Step 30 source hashes, stages complete '
                             'replacement\n'
                             'modules and tests them, then backs up both changed files. It does not install\n'
                             'packages, access a network, render images, train, or alter old generated '
                             'data.\n'
                             'The multi-file installation is not an atomic transaction; rollback is\n'
                             'best-effort and content-guarded so later changes are not blindly overwritten.\n'
                             '\n'
                             '## Checks and their limits\n'
                             '\n'
                             'The new pure tests run complete source checks for all 20 combinations of '
                             'actor\n'
                             'count and phase arrangement. They enforce persistent IDs, exact prescribed\n'
                             'motion, floor clearance, four planted material anchors per person, '
                             'wall/ceiling\n'
                             'containment, separating body boxes, and camera framing. Camera rig hashes '
                             'must\n'
                             'be identical across all 20 combinations. They also reject invalid profiles,\n'
                             'corrupted samples, missing actors/times and unsafe output paths.\n'
                             '\n'
                             'The native exporter saves and reopens the `.blend`, then uses the existing '
                             'audit\n'
                             'at all 96 source samples. It checks fixed camera signatures and moves the '
                             'actual\n'
                             'inspector to confirm other object transforms do not change. Room-specific '
                             'native\n'
                             'checks inspect six room surfaces and four lights, compare camera '
                             'poses/intrinsics\n'
                             "to the profile, and compare analytical pinhole projections to Blender's "
                             'camera\n'
                             'projection for every joint/sample/camera. At ten actors this is 122,880 '
                             'projection\n'
                             'checks. These are construction checks, NOT observer performance evaluation.\n'
                             '\n'
                             'The assistant environment has no Blender runtime available. Pure tests and\n'
                             'installer checks do not substitute for native execution. The operator command\n'
                             'above is the native acceptance step. GUI smoothness, navigability, actual\n'
                             'scene-light appearance and visual acceptance require the local operator.\n'
                             '\n'
                             'No physically valid dance, balance, support forces, self-collision freedom,\n'
                             'anatomical realism, perceptual landmark visibility or learned reconstruction '
                             'is\n'
                             'established. Conservative disjoint boxes establish only separation between\n'
                             'these actor surfaces. Between-sample native interpolation is a preview; the\n'
                             'canonical checks remain at the original sample times.\n'
                             '\n'
                             '## Return evidence\n'
                             '\n'
                             'Return terminal output, `data/box_stage_10_inspection_report.json`, and one\n'
                             'screenshot showing the room and dancers. A failure should return\n'
                             '`data/box_stage_10_inspection.log`; do not relax checks to force a pass.\n'
                             '\n'
                             '## Primary references used for this implementation\n'
                             '\n'
                             '- Blender 5.0 Camera API: '
                             'https://docs.blender.org/api/5.0/bpy.types.Camera.html\n'
                             '- Blender 5.0 Workbench introduction: '
                             'https://docs.blender.org/manual/en/5.0/render/workbench/introduction.html\n'
                             '- Blender 5.0 lights: '
                             'https://docs.blender.org/manual/en/5.0/render/lights/light_object.html\n'}

MODIFIED = {"src/render_scene.py", "src/inspection_scene.py"}
TESTS = ('test_scene_contract.py', 'test_releve_sequence.py', 'test_releve_observations.py', 'test_orthographic_lift.py', 'test_lifting_baseline.py', 'test_first_surface.py', 'test_mesh_rays.py', 'test_occlusion_sequence.py', 'test_occlusion_observations.py', 'test_inspection_scene.py', 'test_box_stage.py')

def digest(data):
    return hashlib.sha256(data).hexdigest()


def path_in(root, name):
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Invalid project-relative path")
    path = root / relative
    for component in (path, *path.parents):
        if component == root:
            break
        if component.is_symlink():
            raise ValueError(f"Refusing symlink: {component}")
    path.resolve().relative_to(root)
    return path


def inspect(root):
    installed = all(path_in(root,n).is_file() and
                    path_in(root,n).read_bytes() == text.encode()
                    for n,text in PAYLOAD.items())
    for name, sha in BASELINE.items():
        path = path_in(root,name)
        expected = digest(PAYLOAD[name].encode()) if installed and name in MODIFIED else sha
        if not path.is_file() or digest(path.read_bytes()) != expected:
            raise ValueError(f"Source differs from the captured checkpoint: {name}. No files installed.")
    if not installed:
        for name in set(PAYLOAD) - MODIFIED:
            if path_in(root,name).exists():
                raise ValueError(f"Destination already exists: {name}. No files installed.")
    return installed


def preflight(root):
    with tempfile.TemporaryDirectory(prefix="dancemotion-box-stage-preflight-") as td:
        stage = Path(td)
        for name in BASELINE:
            target = stage/name
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(path_in(root,name).read_bytes())
        for name,text in PAYLOAD.items():
            target = stage/name
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_text(text)
            if name.endswith(".py"):
                compile(text,name,"exec")
        for name in TESTS:
            print("Preflight:",name,flush=True)
            subprocess.run([sys.executable,str(stage/"tests"/name)],cwd=stage,
                           check=True,timeout=480)
    print(f"STEP31_BOX_STAGE_PREFLIGHT_PASS ({len(TESTS)} test scripts; no Blender execution)",flush=True)


def publish(path, data, replace=False):
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp = tempfile.mkstemp(prefix=path.name+".",dir=path.parent)
    try:
        with os.fdopen(fd,"wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            os.replace(tmp,path)
        else:
            os.link(tmp,path)  # Create only; never overwrite a newly occupied path.
    finally:
        Path(tmp).unlink(missing_ok=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check",action="store_true")
    group.add_argument("--apply",action="store_true")
    args=parser.parse_args()
    root=Path.cwd().resolve()
    print("Project:",root,flush=True)
    already=inspect(root)
    for name in PAYLOAD:
        print(("Replace: " if name in MODIFIED else "Add: ")+name,flush=True)
    preflight(root)
    if args.check:
        print("STEP31_BOX_STAGE_CHECKED: project files unchanged")
        return
    if already:
        print("STEP31_BOX_STAGE_ALREADY_INSTALLED")
        return
    if inspect(root):
        raise RuntimeError("Installation state changed during preflight")
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    backup=path_in(root,f"data/source_backups/step31-box-stage-{stamp}")
    backup.mkdir(parents=True,exist_ok=False)
    old={name:path_in(root,name).read_bytes() for name in MODIFIED}
    for name,data in old.items():
        target=backup/name
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(data)
    receipt={"status":"prepared", "modified":sorted(MODIFIED),
             "old_sha256":{n:digest(v) for n,v in old.items()},
             "new_sha256":{n:digest(t.encode()) for n,t in PAYLOAD.items()},
             "native_blender_tests":"not_run_by_installer"}
    (backup/"manifest.json").write_text(json.dumps(receipt,indent=2)+"\n")
    written=[]
    try:
        for name,text in PAYLOAD.items():
            path=path_in(root,name)
            if name in MODIFIED:
                if path.read_bytes()!=old[name]:
                    raise RuntimeError(f"Concurrent source change: {name}")
            elif path.exists():
                raise RuntimeError(f"Concurrent file creation: {name}")
            publish(path,text.encode(),replace=name in MODIFIED)
            written.append(name)
            print("Installed:",name,flush=True)
        receipt["status"]="installed"
        (backup/"manifest.json").write_text(json.dumps(receipt,indent=2)+"\n")
    except BaseException:
        conflicts=[]
        for name in reversed(written):
            try:
                path=path_in(root,name)
                if not path.is_file() or path.read_bytes()!=PAYLOAD[name].encode():
                    conflicts.append(name)
                    continue
                if name in old:
                    publish(path,old[name],replace=True)
                else:
                    path.unlink()
            except Exception:
                conflicts.append(name)
        receipt["status"]="failed"
        receipt["rollback_conflicts"]=conflicts
        (backup/"manifest.json").write_text(json.dumps(receipt,indent=2)+"\n")
        print("Installation failed; checkpoint:",backup,file=sys.stderr)
        if conflicts:
            print("Later changes preserved; inspect:",conflicts,file=sys.stderr)
        raise
    print("Checkpoint:",backup)
    print("STEP31_BOX_STAGE_INSTALLED")
    print("Next: generate the room source and export with Blender; read docs/step31_box_stage.md. No model trained.")


if __name__=="__main__":
    try:
        main()
    except (ValueError,OSError,RuntimeError,subprocess.SubprocessError) as error:
        print("STEP31_BOX_STAGE_STOP:",error,file=sys.stderr)
        sys.exit(1)
