"""Generic Blender renderer for DanceMotion scene manifests."""

import bpy
import json
import sys
from pathlib import Path
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kinematics import make_dancer
from body_geometry import make_body_geometry, floor_clearances
from contact import make_foot_contacts, contact_positions
from shoe_geometry import shoe_mesh

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
source = Path(args[0]) if args else ROOT / "data" / "pose_scene.json"

clip = json.loads(source.read_text())
assert clip["schema"] == "dancemotion.scene.v1"
assert clip["frames"]

rig = make_dancer()
volumes = make_body_geometry(rig)
contacts = make_foot_contacts()

out = ROOT / "renders" / source.stem
out.mkdir(parents=True, exist_ok=True)

bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)

scene = bpy.context.scene
scene.render.engine = "BLENDER_WORKBENCH"
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGB"
scene.render.resolution_percentage = 100
scene.render.pixel_aspect_x = 1
scene.render.pixel_aspect_y = 1
scene.display.shading.color_type = "MATERIAL"
scene.render.fps = int(clip["fps"])


def mat(name, rgb):
    result = bpy.data.materials.new(name)
    result.diffuse_color = (*rgb, 1)
    return result


blue = mat("Body", (0.12, 0.43, 0.92))
cyan = mat("Foot", (0.08, 0.74, 0.85))
orange = mat("Pelvis", (1.0, 0.45, 0.08))
red = mat("Head", (0.92, 0.18, 0.20))
green = mat("Palms", (0.1, 0.9, 0.3))
gray = mat("Floor", (0.3, 0.3, 0.32))


def sphere(name, radius, color):
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=12, ring_count=8, radius=1
    )
    obj = bpy.context.object
    obj.name = name
    obj.scale = (radius,) * 3
    obj.data.materials.append(color)
    return obj


def rod(name, radius, color):
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=12, radius=1, depth=1
    )
    obj = bpy.context.object
    obj.name = name
    obj.scale = (radius, radius, 1)
    obj.data.materials.append(color)
    return obj


def appearance(volume):
    name = volume.name

    if name.endswith("palm_pad"):
        return green
    if name == "head_volume":
        return red
    if name == "pelvis_volume":
        return orange
    if any(x in name for x in (
        "hindfoot", "midfoot",
        "forefoot", "mtp", "toe"
    )):
        return cyan

    return blue


FOOT_JOINTS = {
    "ankle", "hindfoot", "midfoot",
    "forefoot", "mtp", "toe",
}


def replaced_by_shoe(volume):
    """Foot segment geometry is supplied by the shoe mesh."""
    return all(
        name.rsplit("_", 1)[-1] in FOOT_JOINTS
        for name in (volume.start, volume.end)
    )


def make_actor(person_id):
    parts = {}

    for volume in volumes:
        if replaced_by_shoe(volume):
            continue

        color = appearance(volume)
        prefix = f"{person_id}.{volume.name}"

        start = sphere(prefix + ".start", volume.radius, color)
        end = None
        body = None

        if volume.start != volume.end:
            end = sphere(prefix + ".end", volume.radius, color)
            body = rod(prefix + ".body", volume.radius, color)

        parts[volume.name] = (start, end, body)

    # One continuous visual shoe surface per foot.
    for side in ("left", "right"):
        mesh = bpy.data.meshes.new(
            f"{person_id}.{side}.shoe_mesh"
        )
        obj = bpy.data.objects.new(
            f"{person_id}.{side}.shoe", mesh
        )
        bpy.context.collection.objects.link(obj)
        mesh.materials.append(cyan)

        parts[f"shoe.{side}"] = (obj, None, None)

    return parts


def update_actor(parts, positions, frame_no):
    for volume in volumes:
        if replaced_by_shoe(volume):
            continue

        start, end, body = parts[volume.name]

        a = Vector(positions[volume.start])
        b = Vector(positions[volume.end])

        start.location = a
        start.keyframe_insert(
            data_path="location", frame=frame_no
        )

        if end is not None:
            end.location = b
            end.keyframe_insert(
                data_path="location", frame=frame_no
            )

            delta = b - a

            body.location = (a + b) / 2
            body.rotation_euler = delta.to_track_quat(
                "Z", "Y"
            ).to_euler()

            body.scale = (
                volume.radius,
                volume.radius,
                delta.length,
            )

            for prop in ("location", "rotation_euler", "scale"):
                body.keyframe_insert(
                    data_path=prop, frame=frame_no
                )


# Floor surface at Z=0.
bpy.ops.mesh.primitive_cube_add(
    size=1, location=(0, 0, -0.04)
)
floor = bpy.context.object
floor.name = "Ground"
floor.scale = (12, 12, 0.08)
floor.data.materials.append(gray)


def camera(name, location, target, scale):
    bpy.ops.object.camera_add(location=location)

    obj = bpy.context.object
    obj.name = name

    obj.rotation_euler = (
        Vector(target) - obj.location
    ).to_track_quat("-Z", "Y").to_euler()

    obj.data.type = "ORTHO"
    obj.data.ortho_scale = scale

    return obj


cameras = {
    "front": (
        camera("front", (0, 7, 2.4), (0, 0, 1.0), 5.8),
        (1100, 750),
    ),
    "diagonal": (
        camera("diagonal", (5, 6, 2.5), (0, 0, 1.0), 6.4),
        (1100, 750),
    ),
    "feet": (
        camera("feet", (0, 3.8, 0.7), (0, 0, 0.28), 5.6),
        (1400, 450),
    ),
}

# Person-centered side cameras for examining foot articulation.
# These are diagnostic cameras, not required observer inputs.
for person in clip["frames"][0]["people"]:
    pid = person["id"]
    x = float(person["root_position"][0])

    cameras[f"shoe_{pid}"] = (
        camera(
            f"shoe_{pid}",
            (x + 2.5, 0, 0.85),
            (x, 0, 0.30),
            1.3,
        ),
        (950, 650),
    )


# Create visible geometry once per persistent identity.
ids = sorted({
    p["id"]
    for frame in clip["frames"]
    for p in frame["people"]
})

actors = {
    pid: make_actor(pid)
    for pid in ids
}

truth_frames = []

for frame in clip["frames"]:
    frame_no = frame["frame"]
    scene.frame_set(frame_no)

    present = {
        p["id"]: p
        for p in frame["people"]
    }

    if len(present) != len(frame["people"]):
        raise ValueError("Duplicate person ID within frame")

    # A person may enter or leave the scene.
    for pid, parts in actors.items():
        visible = pid in present

        for objects in parts.values():
            for obj in objects:
                if obj is not None:
                    obj.hide_render = not visible
                    obj.keyframe_insert(
                        data_path="hide_render",
                        frame=frame_no,
                    )

    people_truth = []

    for person in frame["people"]:
        positions, orientations = rig.forward(
            rotations=person["local_rotations"],
            root_position=person["root_position"],
        )

        clearances = floor_clearances(
            positions, volumes
        )

        if min(clearances.values()) < -1e-7:
            raise ValueError(
                f"Ground penetration: {person['id']}"
            )

        update_actor(
            actors[person["id"]],
            positions,
            frame_no,
        )

        # Audit the actual visible shoe surface.
        shoe_clearances = {}

        for side in ("left", "right"):
            vertices, _ = shoe_mesh(
                positions, orientations, side
            )
            shoe_clearances[side] = min(
                vertex[2] for vertex in vertices
            )

        if min(shoe_clearances.values()) < -1e-7:
            raise ValueError(
                f"Shoe penetrates floor: {person['id']}"
            )

        points = contact_positions(
            positions, orientations, contacts
        )

        people_truth.append({
            "id": person["id"],
            "intent_label": person.get("intent_label"),
            "root_position": person["root_position"],
            "local_rotations": person["local_rotations"],
            "joints_world": {
                n: list(xyz)
                for n, xyz in positions.items()
            },
            "orientations_world": {
                n: list(q)
                for n, q in orientations.items()
            },
            "contact_points_world": {
                n: list(xyz)
                for n, xyz in points.items()
            },
            "capsule_floor_clearances": clearances,
            "shoe_surface_floor_clearances": shoe_clearances,
        })

    truth_frames.append({
        "frame": frame_no,
        "people": people_truth,
        "views": {},
    })


scene.frame_start = min(
    f["frame"] for f in clip["frames"]
)
scene.frame_end = max(
    f["frame"] for f in clip["frames"]
)

bpy.context.view_layer.update()

calibration = {}

for name, (cam, size) in cameras.items():
    calibration[name] = {
        "projection": "orthographic",
        "resolution": list(size),
        "ortho_scale": cam.data.ortho_scale,
        "matrix_world": [
            list(row) for row in cam.matrix_world
        ],
    }


# Render each frame from the authoritative FK state.
for truth in truth_frames:
    frame_no = truth["frame"]
    scene.frame_set(frame_no)

    # Deform the continuous shoe meshes for this frame.
    for person in truth["people"]:
        pid = person["id"]

        for side in ("left", "right"):
            vertices, faces = shoe_mesh(
                person["joints_world"],
                person["orientations_world"],
                side,
            )

            obj = actors[pid][f"shoe.{side}"][0]
            mesh = obj.data

            mesh.clear_geometry()
            mesh.from_pydata(vertices, [], faces)
            mesh.update()

    bpy.context.view_layer.update()

    for name, (cam, size) in cameras.items():
        scene.camera = cam
        scene.render.resolution_x = size[0]
        scene.render.resolution_y = size[1]

        filename = f"{name}_{frame_no:04d}.png"
        scene.render.filepath = str(out / filename)

        bpy.ops.render.render(write_still=True)

        projections = {}

        for person in truth["people"]:
            projected = {}

            for joint, xyz in person["joints_world"].items():
                uv = world_to_camera_view(
                    scene, cam, Vector(xyz)
                )

                projected[joint] = [
                    uv.x * size[0],
                    (1 - uv.y) * size[1],
                ]

            projections[person["id"]] = projected

        truth["views"][name] = {
            "image": str(
                (out / filename).relative_to(ROOT)
            ),
            "joints_projected_pixels": projections,
        }


result = {
    "schema": "dancemotion.observation.v1",
    "source_manifest": str(source.relative_to(ROOT)),
    "rig": {
        name: {
            "parent": j.parent,
            "offset": list(j.offset),
        }
        for name, j in rig.joints.items()
    },
    "cameras": calibration,
    "frames": truth_frames,
}

labels = ROOT / "data" / (
    f"{source.stem}_observations.json"
)

labels.write_text(json.dumps(result, indent=2))

scene.frame_set(scene.frame_start)
scene.camera = cameras["front"][0]
scene.render.resolution_x = cameras["front"][1][0]
scene.render.resolution_y = cameras["front"][1][1]

blendfile = ROOT / "scenes" / (
    f"{source.stem}.blend"
)

# Static scenes can be saved directly. For sequences,
# meshes are updated per rendered frame, not keyframed.
if len(truth_frames) == 1:
    bpy.ops.wm.save_as_mainfile(
        filepath=str(blendfile)
    )
else:
    blendfile = None

print("SCENE_RENDER_SUCCESS")
print("People:", len(ids))
print("Frames:", len(truth_frames))
print("Joints/person:", len(rig.joints))
print("Rendered views:", len(truth_frames) * len(cameras))
print("Images:", out)
print("Ground truth:", labels)
print("Scene:", blendfile or
      "Not saved: animated shoe playback not implemented")
