"""Check controlled overlap and recorded first-surface ray evidence.

Nearestness and no-hit results remain recorded Blender measurements. A first
surface owned by the target does not establish anatomical joint visibility.
"""
import argparse
import base64
import hashlib
import html
import json
import math
from pathlib import Path

from first_surface import SURFACE_RAY_SEMANTICS, validate_surface_ray
from kinematics import make_dancer
from make_occlusion_sequence import analyze_clip, WITNESSES, MINIMUM_DIAGONAL_GAP_PX
from make_releve_sequence import _write_json
from surface_geometry import body_capsules, evaluate_surface
from verify_scene_observations import verify_scene_observations, _inside, _require, _coverage_bounds

ROOT = Path(__file__).resolve().parents[1]
WITNESS_TOLERANCE_M = 2e-6


def expected_objects(states, capsules):
    result = {"Ground": None}
    for pid in states:
        for capsule in capsules:
            prefix = f"{pid}.{capsule.name}"
            result[prefix + ".start"] = pid
            if capsule.start != capsule.end:
                result[prefix + ".end"] = pid
                result[prefix + ".body"] = pid
        for side in ("left", "right"):
            result[f"{pid}.{side}.shoe"] = pid
    return result


def check_geometry_witness(hit, states, capsules):
    """Validate named primitive vertices, without claiming global nearestness."""
    if hit is None:
        return
    owner, name = hit["owner_id"], hit["object_name"]
    triangle, tolerance = hit["triangle_world"], WITNESS_TOLERANCE_M
    if owner is None:
        _require(name == "Ground", "Unknown environment object")
        for point in triangle:
            _require(abs(abs(point[0])-6) <= tolerance and abs(abs(point[1])-6) <= tolerance
                     and min(abs(point[2]), abs(point[2]+.08)) <= tolerance,
                     "Ground witness is not a rendered cube vertex")
        return
    positions, surface = states[owner]
    for side in ("left", "right"):
        if name == f"{owner}.{side}.shoe":
            shoe, indices = surface["shoes"][side], []
            for point in triangle:
                matches = [i for i, vertex in enumerate(shoe["vertices"])
                           if math.dist(point, vertex) <= tolerance]
                _require(len(matches) == 1, "Shoe witness vertex is not canonical")
                indices.append(matches[0])
            _require(any(set(indices) == set(face) for face in shoe["faces"]),
                     "Shoe witness is not a canonical triangle")
            return
    for capsule in capsules:
        prefix = f"{owner}.{capsule.name}."
        if name not in (prefix+"start", prefix+"end", prefix+"body"):
            continue
        start, end = positions[capsule.start], positions[capsule.end]
        if name.endswith(".body"):
            axis = [b-a for a, b in zip(start, end)]
            length2 = sum(x*x for x in axis)
            _require(length2 > 0, "Collapsed witness body")
            for point in triangle:
                t = sum((point[i]-start[i])*axis[i] for i in range(3))/length2
                radial = math.dist(point, [start[i]+t*axis[i] for i in range(3)])
                _require(min(abs(t), abs(t-1))*math.sqrt(length2) <= tolerance
                         and abs(radial-capsule.radius) <= tolerance,
                         "Cylinder witness is not on a rendered endpoint ring")
        else:
            center = start if name.endswith(".start") else end
            for point in triangle:
                _require(abs(math.dist(point, center)-capsule.radius) <= tolerance,
                         "Sphere witness is not on the named canonical sphere")
        return
    raise ValueError("Witness object is not a canonical body part")


def verify_observations(clip, data, root):
    motion_report = analyze_clip(clip)
    report = verify_scene_observations(clip, data, root)
    _require(data.get("surface_ray_semantics") == SURFACE_RAY_SEMANTICS,
             "Missing or changed first-surface semantics")
    rig = make_dancer()
    capsules = body_capsules(rig)
    counts = {camera: {} for camera in data["cameras"]}
    by_person = {camera: {} for camera in data["cameras"]}
    ray_count = hit_count = control_count = 0
    minimum_diagonal_gap = math.inf
    for frame in data["frames"]:
        states = {}
        for person in frame["people"]:
            p, q = rig.forward(person["local_rotations"], person["root_position"])
            states[person["id"]] = (p, evaluate_surface(p, q, capsules))
        registry = expected_objects(states, capsules)
        geometry = frame.get("surface_ray_geometry")
        _require(isinstance(geometry, dict) and set(geometry) == {"object_owners", "triangle_count"},
                 "Missing or malformed ray geometry registry")
        _require(geometry["object_owners"] == registry, "Ray geometry ownership registry differs from present objects")
        _require(type(geometry["triangle_count"]) is int and geometry["triangle_count"] > 0,
                 "Ray geometry must contain triangles")
        camera = data["cameras"]["diagonal"]
        bounds = sorted(_coverage_bounds(p, s, camera, "body", capsules) for p, s in states.values())
        for first, second in zip(bounds, bounds[1:]):
            gap = second[0]-first[2]
            _require(gap >= MINIMUM_DIAGONAL_GAP_PX, "Diagonal actor bounds lack the required separation")
            minimum_diagonal_gap = min(minimum_diagonal_gap, gap)
        for camera_name, camera in data["cameras"].items():
            rays = frame["views"][camera_name].get("joint_surface_rays")
            _require(isinstance(rays, dict) and set(rays) == set(states),
                     "First-surface ray identities differ from present actors")
            for pid, (positions, surface) in states.items():
                _require(isinstance(rays[pid], dict) and set(rays[pid]) == set(positions),
                         "Incomplete first-surface joint coverage")
                actor_counts = by_person[camera_name].setdefault(pid, {})
                for joint, point in positions.items():
                    record = rays[pid][joint]
                    label = validate_surface_ray(record, point, camera, pid, registry)
                    check_geometry_witness(record["hit"], states, capsules)
                    counts[camera_name][label] = counts[camera_name].get(label, 0)+1
                    actor_counts[label] = actor_counts.get(label, 0)+1
                    ray_count += 1
                    hit_count += record["hit"] is not None
        for control in WITNESSES:
            c, p, j, owner = (control[k] for k in ("camera", "target_id", "joint", "expected_owner_id"))
            hit = frame["views"][c]["joint_surface_rays"][p][j]["hit"]
            _require(hit is not None and hit["owner_id"] == owner,
                     f"First-surface control failed: frame {frame['frame']} {c} {p}/{j}")
            control_count += 1
    _require(ray_count == report["projections_checked"], "Incomplete projection/ray accounting")
    report.update({
        "schema": "dancemotion.occlusion_observation_report.v1",
        "status": "OCCLUSION_SEQUENCE_VERIFIED" if report["complete_sequence"] else "OCCLUSION_SMOKE_VERIFIED",
        "source_motion_analysis": motion_report,
        "surface_ray_semantics": SURFACE_RAY_SEMANTICS,
        "surface_rays_checked": ray_count, "hit_witnesses_checked": hit_count,
        "witness_vertex_tolerance_m": WITNESS_TOLERANCE_M,
        "surface_ray_counts_by_camera": counts,
        "surface_ray_counts_by_camera_and_person": by_person,
        "fixture_ray_controls_checked": control_count,
        "fixture_ray_controls": list(WITNESSES),
        "minimum_diagonal_horizontal_surface_gap_px": minimum_diagonal_gap,
    })
    report["limitations"] += [
        "A target-owned first surface does not establish anatomical landmark visibility or absence of self-occlusion",
        "Camera-plane-to-center segments are geometric queries; raster antialiasing and camera clipping are not visibility evidence",
        "Witness vertices are checked against named primitives, but nearestness and no-hit remain recorded renderer query evidence",
        "Known identities, calibration and canonical joint centers remain privileged simulator/evaluator information",
    ]
    return report


def make_overlay(data, root):
    frame = next((f for f in data["frames"] if f["frame"] == 37), data["frames"][0])
    names = ("front", "diagonal")
    sizes = [data["cameras"][name]["resolution"] for name in names]
    width, height = sum(s[0] for s in sizes)+72, max(s[1] for s in sizes)+154
    elements = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
                '<rect width="100%" height="100%" fill="#f5f7fa"/>', '<g font-family="sans-serif" fill="#172333">',
                f'<text x="24" y="29" font-size="22">First surface along projected-joint rays · frame {frame["frame"]} · t={frame["time_seconds"]:.6f} s</text>',
                '<text x="24" y="54" font-size="16">Green: target actor first. Magenta: another actor first. Gold: environment. Gray: no surface hit.</text>',
                '<text x="24" y="76" font-size="16">Simulator diagnostic: centers and identities are supplied. These colors do not label anatomical landmark visibility.</text>']
    colors = {"target_owner":"#67ff9b", "other_actor":"#ff4ac8", "environment":"#ffc45b", "no_hit":"#cbd5e1"}
    x = 24
    for name, (w, h) in zip(names, sizes):
        view = frame["views"][name]
        raw = _inside(view["image"], Path(root).resolve(), "Overlay image").read_bytes()
        _require(hashlib.sha256(raw).hexdigest() == view["sha256"], "Overlay image changed")
        elements += [f'<text x="{x}" y="102" font-size="18">{html.escape(name)}</text>', f'<g transform="translate({x} 114)">',
                     f'<image width="{w}" height="{h}" href="data:image/png;base64,{base64.b64encode(raw).decode()}"/>']
        for pid, joints in view["joints_projected_pixels"].items():
            for joint, (u, v) in joints.items():
                label = view["joint_surface_rays"][pid][joint]["classification"]
                if label in colors:
                    title = html.escape(f"{pid}/{joint}: {label}")
                    elements.append(f'<circle cx="{u:.6f}" cy="{v:.6f}" r="3.3" fill="{colors[label]}" stroke="#152231" stroke-width="0.8"><title>{title}</title></circle>')
            u, v = joints["pelvis"]
            elements.append(f'<text x="{u+9:.3f}" y="{v-7:.3f}" font-size="14" fill="#fff" stroke="#152231" stroke-width="3" paint-order="stroke">{html.escape(pid)}</text>')
        elements.append('</g>')
        x += w+24
    return ('\n'.join(elements+['</g>', '</svg>'])+'\n').encode(), frame["frame"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", nargs="?", type=Path, default=ROOT/"data/occlusion_smoke_observations.json")
    args = parser.parse_args()
    try:
        observations = args.observations.resolve()
        _require(observations.is_relative_to(ROOT/"data"), "Observations must be inside project data/")
        raw = observations.read_bytes()
        data = json.loads(raw)
        source = _inside(data.get("source_manifest"), ROOT, "Source")
        source_raw = source.read_bytes()
        report = verify_observations(json.loads(source_raw), data, ROOT)
        stem = observations.stem.removesuffix("_observations")
        destination, overlay = observations.with_name(stem+"_report.json"), observations.with_name(stem+"_overlay.svg")
        _require(destination not in (observations, source) and overlay not in (observations, source), "Derived output collides with input")
        for path in (destination, overlay):
            _require(not path.is_symlink() and (not path.exists() or path.is_file()), "Refusing nonregular derived output")
        svg, frame = make_overlay(data, ROOT)
        _require(observations.read_bytes() == raw and source.read_bytes() == source_raw, "Inputs changed during verification")
        overlay.write_bytes(svg)
        report["observations_sha256"] = hashlib.sha256(raw).hexdigest()
        report["overlay"] = {"path": str(overlay.relative_to(ROOT)), "frame":frame, "sha256":hashlib.sha256(svg).hexdigest()}
        _write_json(destination, report)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        parser.exit(1, f"OCCLUSION_VERIFICATION_FAILED: {error}\n")
    print(report["status"])
    print("Source frames:", report["source_frame_count"], "Rendered frames:", report["rendered_frame_count"])
    print("Images:", report["image_count"], "Projections and rays:", report["surface_rays_checked"])
    print("Independent fixture controls:", report["fixture_ray_controls_checked"])
    print("Minimum diagonal separation (pixels):", report["minimum_diagonal_horizontal_surface_gap_px"])
    for name in ("front", "diagonal"):
        print(name, report["surface_ray_counts_by_camera_and_person"][name])
    print("Report:", destination)
    print("Overlay:", overlay)
    print("First-surface ownership is geometric evidence; anatomical visibility and learned tracking remain unmeasured.")


if __name__ == "__main__":
    main()
