"""Verifier contract tests with hand-built observations and blank PNG fixtures.

These fixtures are NOT Blender render evidence. Recorded audit values are
synthetic test inputs. Real images/geometry/playback still need the local run.
"""

import copy
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from camera_geometry import project_orthographic
from kinematics import make_dancer
from make_releve_sequence import build_clip
from scene_contract import surface_specification
from shoe_geometry import shoe_region_indices
from surface_geometry import body_capsules, evaluate_surface
from verify_releve_sequence import verify_observations


# Exact calibration values from the uploaded Step 26 observation fixture.
# Embedded here so the verifier tests require no previous data files or renders.
MEASURED_CAMERAS = {
    "front": {"projection": "orthographic", "resolution": [1100, 750],
              "ortho_scale": 5.800000190734863,
              "matrix_world": [
                  [-1.0, -6.691534792935272e-08, -1.025371574314704e-07, 0.0],
                  [-8.742277657347586e-08, -0.19611608982086182, 0.9805806875228882, 7.0],
                  [-8.572508392035161e-08, 0.9805806875228882, 0.19611608982086182, 2.4000000953674316],
                  [0.0, 0.0, 0.0, 1.0]]},
    "diagonal": {"projection": "orthographic", "resolution": [1100, 750],
                 "ortho_scale": 6.400000095367432,
                 "matrix_world": [
                     [-0.7682212591171265, -0.12074414640665054, 0.6286946535110474, 5.0],
                     [0.6401844024658203, -0.1448928266763687, 0.7544335722923279, 6.0],
                     [-9.204484996416795e-08, 0.9820523858070374, 0.18860827386379242, 2.5],
                     [0.0, 0.0, 0.0, 1.0]]},
    "feet": {"projection": "orthographic", "resolution": [1400, 450],
             "ortho_scale": 5.599999904632568,
             "matrix_world": [
                 [-1.0, -7.676368340980844e-08, -9.643954257398946e-08, 0.0],
                 [-8.742277657347586e-08, -0.10985730588436127, 0.9939473867416382, 3.799999952316284],
                 [-8.689364960901003e-08, 0.9939473867416382, 0.10985730588436127, 0.699999988079071],
                 [0.0, 0.0, 0.0, 1.0]]},
}


def png(width, height):
    def chunk(kind, payload):
        return (struct.pack(">I", len(payload)) + kind + payload
                + struct.pack(">I", zlib.crc32(kind + payload)))
    pixels = (b"\0" + bytes(3 * width)) * height
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b""))


def observation_fixture(root, clip):
    """Keep metadata/geometry explicit; no bpy, image inference, or fake render."""
    source = root / "data" / "releve_sequence.json"
    source.parent.mkdir()
    source.write_text(json.dumps(clip, indent=2) + "\n")
    source_bytes = source.read_bytes()
    rig = make_dancer()
    capsules = body_capsules(rig)
    ids = [p["id"] for p in clip["frames"][0]["people"]]
    # Camera transforms originate in the supplied, measured static fixture.
    # Diagnostic test views deliberately reuse a wide camera; actual camera
    # fitting is exercised only by the user's Blender run and its observations.
    measured = MEASURED_CAMERAS
    cameras = {name: copy.deepcopy(measured[name]) for name in ("front", "diagonal", "feet")}
    cameras.update({f"shoe_{pid}": copy.deepcopy(measured["front"]) for pid in ids})
    for camera in cameras.values():
        camera.update(sensor_fit="HORIZONTAL", shift=[0.0, 0.0],
                      pixel_aspect=[1.0, 1.0], resolution_percentage=100)
    scope = {
        "front": {"purpose": "scene", "target_ids": ids, "coverage": "body"},
        "diagonal": {"purpose": "scene", "target_ids": ids, "coverage": "body"},
        "feet": {"purpose": "diagnostic", "target_ids": ids, "coverage": "shoes"},
        **{f"shoe_{pid}": {"purpose": "diagnostic", "target_ids": [pid], "coverage": "shoes"}
           for pid in ids},
    }
    image_dir = root / "renders" / "fixture"
    image_dir.mkdir(parents=True)
    pngs = {tuple(c["resolution"]): png(*c["resolution"]) for c in cameras.values()}
    frames = []
    for frame in clip["frames"]:
        people = []
        for original in frame["people"]:
            positions, orientations = rig.forward(original["local_rotations"], original["root_position"])
            surface = evaluate_surface(positions, orientations, capsules)
            people.append({**copy.deepcopy(original), "joints_world": positions,
                           "orientations_world": orientations,
                           "surface_floor_clearances": surface["clearances"],
                           "shoe_region_samples": surface["shoe_region_samples"]})
        views = {}
        for name, camera in cameras.items():
            image = image_dir / f"{name}_{frame['frame']:04d}.png"
            raw = pngs[tuple(camera["resolution"])]
            image.write_bytes(raw)
            views[name] = {
                "image": str(image.relative_to(root)), "sha256": hashlib.sha256(raw).hexdigest(),
                "joints_projected_pixels": {
                    p["id"]: {j: list(project_orthographic(xyz, camera)) for j, xyz in p["joints_world"].items()}
                    for p in people},
            }
        frames.append({"frame": frame["frame"], "sample_index": frame["frame"] - 1,
                       "time_seconds": (frame["frame"] - 1) / clip["fps"],
                       "people": people, "views": views,
                       "geometry_audit": {"shoe_vertices_checked": 3 * 172,
                                          "body_primitives_checked": 3 * sum(1 if c.start == c.end else 3 for c in capsules),
                                          "max_shoe_vertex_error_m": 0.0,
                                          "max_body_transform_error_m": 0.0,
                                          "max_shoe_clearance_error_m": 0.0}})
    result = {
        "schema": "dancemotion.observation.v2", "fps": clip["fps"],
        "source_manifest": str(source.relative_to(root)), "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "render_selection": {"source_frame_numbers": list(range(1, 97)),
                             "rendered_frame_numbers": list(range(1, 97))},
        "rig": {n: {"parent": j.parent, "offset": list(j.offset)} for n, j in rig.joints.items()},
        "surface_geometry": surface_specification(rig), "cameras": cameras,
        "camera_scope": scope, "frames": frames,
    }
    # A round trip is deliberate: production input comes from a JSON boundary.
    return json.loads(json.dumps(result))


clip = build_clip()
rejections = 0
with tempfile.TemporaryDirectory(prefix="dancemotion-observation-test-") as temporary:
    root = Path(temporary)
    data = observation_fixture(root, clip)
    full = verify_observations(clip, data, root)
    assert full["complete_sequence"] and full["status"] == "RELEVE_SEQUENCE_VERIFIED"
    assert full["image_count"] == 576 and full["projections_checked"] == 55296
    assert full["joint_states_checked"] == 9216
    print("PASS: full hand-built fixture checks all 96 frames / 576 images / 55,296 projections")

    smoke = copy.deepcopy(data)
    smoke["frames"] = [f for f in smoke["frames"] if f["frame"] in (1, 37, 73)]
    smoke["render_selection"]["rendered_frame_numbers"] = [1, 37, 73]
    small = verify_observations(clip, smoke, root)
    assert not small["complete_sequence"] and small["status"] == "RELEVE_SMOKE_VERIFIED"
    assert small["rendered_time_seconds"] == [0.0, 1.5, 3.0]
    assert small["image_count"] == 18 and small["projections_checked"] == 1728
    print("PASS: sparse fixture keeps original timestamps and cannot earn complete-sequence status")

    tied = copy.deepcopy(smoke)
    person = tied["frames"][0]["people"][0]
    positions, orientations = make_dancer().forward(person["local_rotations"], person["root_position"])
    surface = evaluate_surface(positions, orientations, body_capsules(make_dancer()))
    region = person["shoe_region_samples"]["left_forefoot"]
    vertices = surface["shoes"]["left"]["vertices"]
    alternate = next(i for i in shoe_region_indices()["forefoot"]
                     if i != region["vertex_index"] and abs(vertices[i][2] - region["clearance"]) <= 1e-10)
    region.update(vertex_index=alternate, position=list(vertices[alternate]), clearance=vertices[alternate][2])
    assert verify_observations(clip, tied, root)["status"] == "RELEVE_SMOKE_VERIFIED"
    print("PASS: an equivalent tied region minimum retains its own correct material vertex")

    def reject(label, mutation, text):
        global rejections
        candidate = copy.deepcopy(smoke)
        mutation(candidate)
        try:
            verify_observations(clip, candidate, root)
        except ValueError as error:
            assert text in str(error), (label, str(error))
        else:
            raise AssertionError("Accepted invalid fixture: " + label)
        rejections += 1
        print("PASS: rejects", label)

    reject("missing rendered frame", lambda d: d["frames"].pop(), "declared render coverage")
    reject("claiming full coverage from a sparse sample",
           lambda d: d["render_selection"].update(rendered_frame_numbers=list(range(1, 97))),
           "declared render coverage")
    reject("changed persistent ID", lambda d: d["frames"][0]["people"][0].update(id="other"), "identity")
    reject("renumbered sparse timestamp", lambda d: d["frames"][1].update(time_seconds=1 / 24), "timestamp")
    reject("source file digest mismatch", lambda d: d.update(source_sha256="0" * 64), "Source manifest SHA")
    reject("changed canonical root", lambda d: d["frames"][0]["people"][0]["root_position"].__setitem__(1, 0.2), "source state")
    reject("FK joint drift", lambda d: d["frames"][0]["people"][0]["joints_world"]["head"].__setitem__(2, 3.0), "joint head")
    reject("region vertex outside its named region",
           lambda d: d["frames"][0]["people"][0]["shoe_region_samples"]["left_forefoot"].update(vertex_index=0),
           "outside its named shoe region")
    reject("region sample disagrees with its material vertex",
           lambda d: d["frames"][0]["people"][0]["shoe_region_samples"]["left_forefoot"]["position"].__setitem__(0, 10.0),
           "region left_forefoot")
    reject("missing view", lambda d: d["frames"][0]["views"].pop("feet"), "frame/view coverage")
    reject("unsupported camera shift", lambda d: d["cameras"]["front"].update(shift=[0.1, 0.0]), "shift")
    reject("calibration resolution mismatch", lambda d: d["cameras"]["front"].update(resolution=[1102, 750]), "PNG dimensions")
    reject("image digest mismatch", lambda d: d["frames"][0]["views"]["front"].update(sha256="0" * 64), "PNG SHA")
    reject("escaped image path", lambda d: d["frames"][0]["views"]["front"].update(image="../outside.png"), "project-relative path")
    reject("incomplete geometry audit", lambda d: d["frames"][0]["geometry_audit"].update(shoe_vertices_checked=515), "incomplete Blender")
    reject("excessive Blender transform error", lambda d: d["frames"][0]["geometry_audit"].update(max_body_transform_error_m=0.001), "geometry error")
    reject("non-finite audit", lambda d: d["frames"][0]["geometry_audit"].update(max_shoe_vertex_error_m=float("nan")), "finite number")
    reject("wrong projection", lambda d: d["frames"][0]["views"]["front"]["joints_projected_pixels"]["dancer_001"]["head"].__setitem__(0, 0.0), "projection")

    def accurate_but_clipped(d):
        d["cameras"]["front"]["ortho_scale"] = 0.5
        for frame in d["frames"]:
            frame["views"]["front"]["joints_projected_pixels"] = {
                p["id"]: {j: list(project_orthographic(xyz, d["cameras"]["front"]))
                          for j, xyz in p["joints_world"].items()} for p in frame["people"]}

    reject("numerically correct projections with clipped targets", accurate_but_clipped, "framing margin")
    image = root / smoke["frames"][0]["views"]["front"]["image"]
    original = image.read_bytes()
    try:
        image.write_bytes(b"not a PNG")
        reject("invalid image header", lambda d: None, "PNG header")
    finally:
        image.write_bytes(original)

print(f"RELEVE_OBSERVATION_TESTS_SUCCESS: full fixture, sparse fixture, equivalent region minimum, {rejections} rejected corruptions")
print("These are verifier contract tests. No Blender render or local video playback occurred.")
