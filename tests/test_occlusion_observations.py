"""Occlusion verifier contracts using explicitly hand-built test evidence.

Blank PNGs, synthetic audit counters, and analytical triangle witnesses are
test inputs, NOT Blender renders or nearest-surface measurements. Six required
control rays have triangles on their named canonical primitives. Other rays
deliberately use no-hit/out-of-frame records. This tests consistency and
accounting, not nearestness, image interpretation, or anatomical visibility.
"""

import copy
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from camera_geometry import project_orthographic
from first_surface import SURFACE_RAY_SEMANTICS, validate_surface_ray
from kinematics import make_dancer
from make_occlusion_sequence import build_clip, WITNESSES
from scene_contract import surface_specification
from surface_geometry import body_capsules, evaluate_surface
from verify_occlusion_sequence import check_geometry_witness, verify_observations


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def unit(a):
    length = math.hypot(*a)
    return tuple(x/length for x in a)


def subtract(a, b):
    return tuple(x-y for x, y in zip(a, b))


def plus(a, b, scale=1.0):
    return tuple(x+scale*y for x, y in zip(a, b))


def camera(origin, target, scale, size):
    """Independent exact look-at construction; no measured Blender matrix."""
    backward = unit(subtract(origin, target))
    right = unit(cross((0.0, 0.0, 1.0), backward))
    up = cross(backward, right)
    matrix = [[right[i], up[i], backward[i], origin[i]] for i in range(3)]
    matrix.append([0.0, 0.0, 0.0, 1.0])
    return {"projection": "orthographic", "resolution": list(size), "ortho_scale": scale,
            "matrix_world": matrix, "sensor_fit": "HORIZONTAL", "shift": [0.0, 0.0],
            "pixel_aspect": [1.0, 1.0], "resolution_percentage": 100}


def segment(point, calibration):
    """Independent plane projection used to construct the test witnesses."""
    matrix = calibration["matrix_world"]
    backward = tuple(matrix[i][2] for i in range(3))
    center = tuple(matrix[i][3] for i in range(3))
    length = dot(subtract(center, point), backward)
    return plus(point, backward, length), tuple(-x for x in backward), length


def triangle_intersection(origin, direction, maximum, triangle):
    """Small independent barycentric intersection for fixture construction."""
    a, b, c = triangle
    edge1, edge2 = subtract(b, a), subtract(c, a)
    h = cross(direction, edge2)
    determinant = dot(edge1, h)
    if abs(determinant) < 1e-14:
        return None
    s = subtract(origin, a)
    u = dot(s, h)/determinant
    q = cross(s, edge1)
    v = dot(direction, q)/determinant
    distance = dot(edge2, q)/determinant
    if min(u, v, 1-u-v) < -1e-10 or not 0 <= distance < maximum:
        return None
    return distance


def sphere_triangle(origin, direction, maximum, center, radius):
    # Intersect a plane one quarter radius upstream of the sphere center.
    # A triangle inscribed in that sphere section surrounds the ray point.
    distance = dot(subtract(center, origin), direction)-radius/4
    if not 0 <= distance < maximum:
        return None
    plane_center = plus(center, direction, -radius/4)
    point = plus(origin, direction, distance)
    offset = subtract(point, plane_center)
    offset_length = math.hypot(*offset)
    ring_radius = radius*math.sqrt(15)/4
    if offset_length >= ring_radius-1e-10:
        return None
    u = (unit(offset) if offset_length > 1e-10 else
         unit(cross(direction, (1.0, 0.0, 0.0) if abs(direction[0]) < .9 else (0.0, 1.0, 0.0))))
    v = cross(direction, u)
    triangle = [plus(plus(plane_center, u, ring_radius*math.cos(angle)),
                     v, ring_radius*math.sin(angle))
                for angle in (0.0, 2*math.pi/3, 4*math.pi/3)]
    measured = triangle_intersection(origin, direction, maximum, triangle)
    if measured is None:
        return None
    return triangle, measured


def cylinder_triangle(origin, direction, maximum, start, end, radius):
    axis = unit(subtract(end, start))
    radial = subtract(direction, tuple(dot(direction, axis)*x for x in axis))
    if math.hypot(*radial) < 1e-10:
        return None
    near = tuple(-x for x in unit(radial))
    sideways = cross(axis, near)
    offsets = [plus(tuple(radius*math.cos(math.pi/6)*x for x in near),
                    sideways, sign*radius*math.sin(math.pi/6)) for sign in (-1, 1)]
    a, b = plus(start, offsets[0]), plus(start, offsets[1])
    c, d = plus(end, offsets[1]), plus(end, offsets[0])
    for triangle in ((a, b, c), (a, c, d)):
        measured = triangle_intersection(origin, direction, maximum, triangle)
        if measured is not None:
            return triangle, measured
    return None


def control_hit(target, calibration, owner, positions, capsules):
    """A valid primitive witness; deliberately not a nearestness calculation."""
    origin, direction, maximum = segment(target, calibration)
    candidates = []
    for capsule in capsules:
        prefix = f"{owner}.{capsule.name}"
        start, end = positions[capsule.start], positions[capsule.end]
        found = sphere_triangle(origin, direction, maximum, start, capsule.radius)
        if found is not None:
            candidates.append((prefix+".start", found))
        if capsule.start != capsule.end:
            found = sphere_triangle(origin, direction, maximum, end, capsule.radius)
            if found is not None:
                candidates.append((prefix+".end", found))
            found = cylinder_triangle(origin, direction, maximum, start, end, capsule.radius)
            if found is not None:
                candidates.append((prefix+".body", found))
    if not candidates:
        raise AssertionError("No analytical control witness on expected actor")
    # Prefer the simple pelvis sphere when the target is its own pelvis.
    chosen = next((c for c in candidates if c[0] == f"{owner}.pelvis_volume.start"), candidates[0])
    name, (triangle, distance) = chosen
    return {"triangle_world": [list(p) for p in triangle],
            "position_world": list(plus(origin, direction, distance)), "distance_m": distance,
            "owner_id": owner, "object_name": name}


def blank_png(width, height):
    def chunk(kind, payload):
        return struct.pack(">I", len(payload))+kind+payload+struct.pack(">I", zlib.crc32(kind+payload))
    pixels = (b"\0"+bytes(3*width))*height
    return (b"\x89PNG\r\n\x1a\n"
            +chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            +chunk(b"IDAT", zlib.compress(pixels))+chunk(b"IEND", b""))


def observation_fixture(root, clip):
    source = root/"data/occlusion_sequence.json"
    source.parent.mkdir()
    source.write_text(json.dumps(clip)+"\n")
    rig, capsules = make_dancer(), body_capsules(make_dancer())
    ids = [p["id"] for p in clip["frames"][0]["people"]]
    cameras = {
        "front": camera((0, 7, 2.4), (0, 0, 1.0), 5.8, (1100, 750)),
        "diagonal": camera((5, 6, 2.5), (0, 0, 1.0), 6.4, (1100, 750)),
        "feet": camera((0, 3.8, .7), (0, 0, .28), 5.6, (1400, 450)),
    }
    # Wide synthetic diagnostic views satisfy their declared shoe coverage;
    # they do not claim to reproduce Blender's actual fitted close-up cameras.
    cameras.update({f"shoe_{pid}": copy.deepcopy(cameras["front"]) for pid in ids})
    scopes = {
        "front": {"purpose": "scene", "target_ids": ids, "coverage": "body"},
        "diagonal": {"purpose": "scene", "target_ids": ids, "coverage": "body"},
        "feet": {"purpose": "diagnostic", "target_ids": ids, "coverage": "shoes"},
        **{f"shoe_{pid}": {"purpose": "diagnostic", "target_ids": [pid], "coverage": "shoes"}
           for pid in ids},
    }
    image_dir = root/"renders/occlusion_contract_fixture"
    image_dir.mkdir(parents=True)
    pngs = {tuple(c["resolution"]): blank_png(*c["resolution"]) for c in cameras.values()}
    frames = []
    for frame in clip["frames"]:
        people, states, owners = [], {}, {"Ground": None}
        for original in frame["people"]:
            pid = original["id"]
            positions, orientations = rig.forward(original["local_rotations"], original["root_position"])
            surface = evaluate_surface(positions, orientations, capsules)
            states[pid] = (positions, surface)
            people.append({**copy.deepcopy(original), "joints_world": positions,
                           "orientations_world": orientations,
                           "surface_floor_clearances": surface["clearances"],
                           "shoe_region_samples": surface["shoe_region_samples"]})
            for capsule in capsules:
                prefix = f"{pid}.{capsule.name}"
                owners[prefix+".start"] = pid
                if capsule.start != capsule.end:
                    owners[prefix+".end"] = owners[prefix+".body"] = pid
            for side in ("left", "right"):
                owners[f"{pid}.{side}.shoe"] = pid
        views = {}
        for name, calibration in cameras.items():
            projections, rays = {}, {}
            width, height = calibration["resolution"]
            for pid, (positions, _) in states.items():
                projections[pid], rays[pid] = {}, {}
                for joint, point in positions.items():
                    u, v = project_orthographic(point, calibration)
                    projections[pid][joint] = [u, v]
                    _, _, distance = segment(point, calibration)
                    label = ("behind_camera" if distance <= 0 else
                             "no_hit" if 0 <= u < width and 0 <= v < height else "out_of_frame")
                    rays[pid][joint] = {"classification": label, "hit": None}
            image = image_dir/f"{name}_{frame['frame']:04d}.png"
            raw = pngs[tuple(calibration["resolution"])]
            image.write_bytes(raw)
            views[name] = {"image": str(image.relative_to(root)), "sha256": hashlib.sha256(raw).hexdigest(),
                           "joints_projected_pixels": projections, "joint_surface_rays": rays}
        for control in WITNESSES:
            name, pid, joint, owner = (control[k] for k in ("camera", "target_id", "joint", "expected_owner_id"))
            hit = control_hit(states[pid][0][joint], cameras[name], owner, states[owner][0], capsules)
            views[name]["joint_surface_rays"][pid][joint] = {
                "classification": "target_owner" if owner == pid else "other_actor", "hit": hit}
        frames.append({"frame": frame["frame"], "sample_index": frame["frame"]-1,
                       "time_seconds": (frame["frame"]-1)/clip["fps"], "people": people, "views": views,
                       "surface_ray_geometry": {"object_owners": owners, "triangle_count": 10000},
                       "geometry_audit": {"shoe_vertices_checked": 3*172,
                                          "body_primitives_checked": 3*sum(1 if c.start == c.end else 3 for c in capsules),
                                          "max_shoe_vertex_error_m": 0.0,
                                          "max_body_transform_error_m": 0.0,
                                          "max_shoe_clearance_error_m": 0.0}})
    numbers = [f["frame"] for f in clip["frames"]]
    result = {"schema": "dancemotion.observation.v2", "fps": clip["fps"],
              "source_manifest": str(source.relative_to(root)),
              "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "render_selection": {"source_frame_numbers": numbers, "rendered_frame_numbers": numbers},
              "rig": {n: {"parent": j.parent, "offset": list(j.offset)} for n, j in rig.joints.items()},
              "surface_geometry": surface_specification(rig), "cameras": cameras,
              "camera_scope": scopes, "surface_ray_semantics": copy.deepcopy(SURFACE_RAY_SEMANTICS),
              "frames": frames}
    return json.loads(json.dumps(result))


def require_rejection(action, expected):
    try:
        action()
    except ValueError as error:
        assert expected in str(error), (expected, str(error))
    else:
        raise AssertionError("Accepted corrupted occlusion contract")


clip = build_clip()
with tempfile.TemporaryDirectory(prefix="dancemotion-occlusion-contract-") as directory:
    root = Path(directory)
    data = observation_fixture(root, clip)
    full = verify_observations(clip, data, root)
    assert full["status"] == "OCCLUSION_SEQUENCE_VERIFIED" and full["complete_sequence"]
    assert full["image_count"] == 576 and full["surface_rays_checked"] == 55296
    assert full["projections_checked"] == full["surface_rays_checked"]
    assert full["fixture_ray_controls_checked"] == full["hit_witnesses_checked"] == 576
    assert full["minimum_diagonal_horizontal_surface_gap_px"] > 10
    assert any("nearestness" in x for x in full["limitations"])
    print("PASS: full hand-built fixture accounts for 96 frames, 576 blank images, 55,296 rays and 576 controls")

    smoke = copy.deepcopy(data)
    smoke["frames"] = [f for f in smoke["frames"] if f["frame"] in (1, 37, 73)]
    smoke["render_selection"]["rendered_frame_numbers"] = [1, 37, 73]
    report = verify_observations(clip, smoke, root)
    assert report["status"] == "OCCLUSION_SMOKE_VERIFIED" and not report["complete_sequence"]
    assert report["rendered_time_seconds"] == [0.0, 1.5, 3.0]
    assert report["surface_rays_checked"] == 1728 and report["image_count"] == 18
    assert report["fixture_ray_controls_checked"] == 18
    print("PASS: sparse coverage retains source timestamps and cannot earn complete-sequence status")

    def reject(label, mutate, expected):
        changed = copy.deepcopy(smoke)
        mutate(changed)
        require_rejection(lambda: verify_observations(clip, changed, root), expected)
        print("PASS: rejects", label)

    def front_record(d, pid="dancer_001"):
        return d["frames"][0]["views"]["front"]["joint_surface_rays"][pid]["pelvis"]

    reject("missing joint ray", lambda d: d["frames"][0]["views"]["front"]["joint_surface_rays"]["dancer_001"].pop("head"),
           "Incomplete first-surface joint coverage")
    reject("unregistered present primitive", lambda d: d["frames"][0]["surface_ray_geometry"]["object_owners"].pop("dancer_001.pelvis_volume.start"),
           "ownership registry differs")
    reject("false hit classification", lambda d: front_record(d, "dancer_002").update(classification="target_owner"),
           "owner and classification disagree")
    reject("triangle assigned to wrong physical primitive",
           lambda d: front_record(d)["hit"].update(object_name="dancer_001.head_volume.start"),
           "Sphere witness is not on the named canonical sphere")
    reject("failed independent overlap control", lambda d: front_record(d, "dancer_002").update(classification="no_hit", hit=None),
           "First-surface control failed")
    reject("renumbered sparse timestamp", lambda d: d["frames"][1].update(time_seconds=1/24), "timestamp")
    reject("missing frame/view image coverage", lambda d: d["frames"][0]["views"].pop("feet"), "frame/view coverage")
    reject("claiming full coverage from sparse images",
           lambda d: d["render_selection"].update(rendered_frame_numbers=list(range(1, 97))),
           "declared render coverage")

    # Focus malformed/numerical witness tests at the public ray validator. The
    # integration cases above establish that the scene verifier invokes it.
    original_record = copy.deepcopy(front_record(smoke))
    original_frame = smoke["frames"][0]
    point = next(p for p in original_frame["people"] if p["id"] == "dancer_001")["joints_world"]["pelvis"]
    calibration = smoke["cameras"]["front"]
    registry = original_frame["surface_ray_geometry"]["object_owners"]
    maximum = segment(point, calibration)[2]

    def reject_witness(label, mutate, expected):
        record = copy.deepcopy(original_record)
        mutate(record)
        require_rejection(lambda: validate_surface_ray(record, point, calibration, "dancer_001", registry), expected)
        print("PASS: rejects", label)

    reject_witness("malformed hit fields", lambda r: r["hit"].pop("triangle_world"), "Hit witness fields differ")
    reject_witness("nonfinite witness distance", lambda r: r["hit"].update(distance_m=float("nan")), "finite number")
    reject_witness("hit at excluded joint endpoint", lambda r: r["hit"].update(distance_m=maximum), "outside the camera-to-center segment")
    reject_witness("hit beyond joint endpoint", lambda r: r["hit"].update(distance_m=maximum+.01), "outside the camera-to-center segment")
    reject_witness("off-ray witness point", lambda r: r["hit"]["position_world"].__setitem__(0, 99.0), "not on its declared ray")
    reject_witness("nonfinite triangle vertex", lambda r: r["hit"]["triangle_world"][0].__setitem__(0, float("inf")), "finite number")

print("OCCLUSION_OBSERVATION_TESTS_SUCCESS: contract fixtures only; no Blender render or nearestness claim")
