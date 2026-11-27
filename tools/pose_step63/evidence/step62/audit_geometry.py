#!/usr/bin/env python3
"""Audit copied Step 59 meshes against Step 62 projections, frustum and rays.

Uses the hash-identified Step62 clipping implementation for frustum counts.
Ray distances are cross-checked with a separately written vectorized
Moller-Trumbore implementation over the copied native triangles. This checks
the supplied snapshots, not a fresh Blender scene extraction or every boundary
classification rule of the production ray implementation.
"""
from __future__ import annotations
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

from audit_step62 import camera_from_signature, digest, project


def geometry(snapshot):
    vertices, triangles, owners, object_names = [], [], [], []
    objects = {}
    for obj in snapshot["objects"]:
        meta = obj["metadata"]
        if meta["type"] != "MESH":
            continue
        name = meta["name"]
        assert name in snapshot["registry"] and not meta["hide_render"]
        matrix = meta["matrix_world"]
        world = [[math.fsum(matrix[i][j] * local[j] for j in range(3)) + matrix[i][3]
                  for i in range(3)] for local in obj["vertices_local"]]
        objects[name] = {"world": world, "source": obj}
        offset = len(vertices)
        vertices.extend(world)
        for tri in obj["loop_triangles"]:
            triangles.append([offset + i for i in tri["vertices"]])
            owners.append(snapshot["registry"][name]["owner_id"])
            object_names.append(name)
    return {"vertices": vertices, "triangles": triangles, "owners": owners}, object_names, objects


class Rays:
    def __init__(self, geo):
        pts = np.asarray(geo["vertices"], dtype=np.float64)[np.asarray(geo["triangles"])]
        self.a = pts[:, 0]
        self.e1 = pts[:, 1] - pts[:, 0]
        self.e2 = pts[:, 2] - pts[:, 0]

    def hits(self, origin, direction, length, endpoint_inclusive):
        # Two-sided intersection. Targets are triangle interiors. The 1e-12
        # barycentric tolerance only absorbs floating-point edge roundoff;
        # acceptance of stored endpoint distances stays at the original 1e-7 m.
        p = np.cross(np.asarray(direction), self.e2)
        det = np.einsum("ij,ij->i", self.e1, p)
        nonparallel = np.abs(det) > 1e-14
        inverse = np.zeros_like(det)
        np.divide(1.0, det, out=inverse, where=nonparallel)
        tvec = np.asarray(origin) - self.a
        u = np.einsum("ij,ij->i", tvec, p) * inverse
        q = np.cross(tvec, self.e1)
        v = np.einsum("ij,j->i", q, np.asarray(direction)) * inverse
        distance = np.einsum("ij,ij->i", self.e2, q) * inverse
        valid = nonparallel & (u >= -1e-12) & (v >= -1e-12) & (u + v <= 1.0 + 1e-12) & (distance >= 0)
        valid &= distance <= length + 1e-7 if endpoint_inclusive else distance < length
        indices = np.flatnonzero(valid)
        return indices, distance[indices]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--return-dir", required=True, type=Path)
    parser.add_argument("--prior-dir", required=True, type=Path)
    parser.add_argument("--step62-source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root, prior = args.return_dir, args.prior_dir
    package = json.loads((args.step62_source / "SHA256SUMS.json").read_text())
    for name in ["dm62_domain.py", "dm62_common.py"]:
        assert digest(args.step62_source / name) == package[name]
    sys.path.insert(0, str(args.step62_source.resolve()))
    from dm62_domain import measure_domain
    manifest = json.loads((root / "return_manifest.json").read_text())
    expected = manifest["files"] | manifest["prior_files_referenced_not_duplicated"]
    ann = json.loads((root / "data/capture_step62_smoke/annotations.json").read_text())
    measurement = json.loads((root / "data/framing_step62/measurements.json").read_text())
    plan_path = "data/occlusion_step59/surface_plan.json"
    assert digest(prior / plan_path) == expected[plan_path]
    plan = json.loads((prior / plan_path).read_text())
    max_ray_delta = max_target_projection = max_target_distance_delta = 0.0
    joint_rays = surface_rays = surface_projections = outside_surfaces = 0
    max_domain_delta = 0.0
    failures = []
    frame_results = []
    for index, frame in enumerate([701, 737, 749, 797]):
        rel = f"data/occlusion_step59/meshes_{frame:06}.json.gz"
        assert digest(prior / rel) == expected[rel] == measurement["samples"][index]["mesh_sha256"]
        snapshot = json.loads(gzip.decompress((prior / rel).read_bytes()))
        assert snapshot["source_frame"] == frame and snapshot["subframe"] == 0.0
        geo, object_names, objects = geometry(snapshot)
        camera = ann["camera_samples"][str(frame)]["camera_framing_001"]
        measured = measure_domain(geo, camera)
        recorded = measurement["framing"][index]["domain"]
        assert set(measured) == set(recorded)
        for key in measured:
            if key != "actors":
                assert measured[key] == recorded[key], (frame, key)
        for owner, row in measured["actors"].items():
            for key, value in row.items():
                if isinstance(value, float):
                    delta = abs(value - recorded["actors"][owner][key])
                    max_domain_delta = max(max_domain_delta, delta)
                    assert delta <= 1e-12, (frame, owner, key, delta)
                else:
                    assert value == recorded["actors"][owner][key], (frame, owner, key)
        evidence = json.loads((root / f"data/framing_step62/evidence_{frame:06}.json").read_text())
        view = next(iter(evidence["views"].values()))
        rays = Rays(geo)
        frame_ray_checks = 0

        def compare_hit(hit, indices, distances, label):
            nonlocal max_ray_delta, frame_ray_checks
            if hit is None:
                if len(indices):
                    failures.append({"frame": frame, "label": label, "reason": "Unexpected numeric hit"})
                return
            if not len(indices):
                failures.append({"frame": frame, "label": label, "reason": "Recorded hit absent"})
                return
            minimum = float(distances.min())
            delta = abs(minimum - hit["distance_m"])
            max_ray_delta = max(max_ray_delta, delta)
            tied = indices[np.abs(distances - minimum) <= 1e-7]
            matching_object = hit["object_name"] in {object_names[int(i)] for i in tied}
            if delta > 1e-7 or not matching_object:
                failures.append({"frame": frame, "label": label, "reason": "Nearest hit differs",
                                 "distance_delta_m": delta, "matching_object_within_endpoint_tolerance": matching_object})
            frame_ray_checks += 1

        for query in view["joint_queries"]:
            surface = query["surface"]
            if surface["classification"] == "outside_camera_domain":
                assert surface["segment"] is None and surface["hit"] is None
                continue
            segment = surface["segment"]
            indices, distances = rays.hits(segment["origin_world"], segment["direction_world"], segment["max_distance_m"], False)
            compare_hit(surface["hit"], indices, distances, query["person_id"] + "/" + query["joint"])
            joint_rays += 1

        sig = camera["native_signature"]
        k, transform = camera_from_signature(sig)
        center = np.asarray([sig["matrix_world"][i][3] for i in range(3)])
        for sid, row in view["surface_samples"].items():
            spec = plan["samples"][sid]
            obj = objects[spec["object_name"]]
            addresses = obj["source"]["loop_triangles"][spec["local_triangle_index"]]["vertices"]
            assert addresses == spec["vertex_indices"]
            target = np.asarray([math.fsum(weight * obj["world"][vertex][axis]
                                          for weight, vertex in zip(spec["barycentric"], addresses))
                                 for axis in range(3)])
            xy, depth = project(target.tolist(), k, transform)
            delta = math.dist(xy, row["projection"]["pixel_xy"])
            max_target_projection = max(max_target_projection, delta)
            assert delta < 1e-8
            assert abs(depth - row["projection"]["camera_depth_m"]) < 1e-10
            surface_projections += 1
            within_clip = sig["clip"][0] <= depth <= sig["clip"][1]
            in_image = 0 <= xy[0] < sig["resolution"][0] and 0 <= xy[1] < sig["resolution"][1]
            assert within_clip == row["projection"]["within_clip"] and in_image == row["projection"]["in_image"]
            if row["state"] == "outside_camera_domain":
                assert not (within_clip and in_image)
                outside_surfaces += 1
                continue
            distance = float(np.linalg.norm(target - center))
            direction = (target - center) / distance
            near_distance = sig["clip"][0] * distance / depth
            origin = center + near_distance * direction
            length = distance - near_distance
            max_target_distance_delta = max(max_target_distance_delta, abs(length - row["target_distance_m"]))
            assert abs(length - row["target_distance_m"]) <= 1e-7
            indices, distances = rays.hits(origin, direction, length, True)
            compare_hit(row["hit"], indices, distances, sid)
            surface_rays += 1
        prior_evidence_path = f"data/occlusion_step59/evidence_{frame:06}.json"
        assert digest(prior / prior_evidence_path) == expected[prior_evidence_path]
        old_evidence = json.loads((prior / prior_evidence_path).read_text())
        # Every reused fixed-camera record in the review page must be an exact
        # copy of the earlier accepted measurements.
        import re
        html = (root / "renders/framing_step62/index.html").read_text()
        html_data = json.loads(re.search(r'<script id="DATA" type="application/json">(.*?)</script>', html, re.S).group(1))
        html_frame = html_data["frames"][index]
        old_by_camera = {v["camera_id"]: v for v in old_evidence["views"].values()}
        fixed_matches = 0
        for v in html_frame["views"]:
            if v["camera_id"].startswith("room_"):
                assert v["surface_samples"] == old_by_camera[v["camera_id"]]["surface_samples"]
                fixed_matches += 1
        frame_results.append({"frame": frame, "mesh_sha256": digest(prior / rel),
                              "world_vertices": len(geo["vertices"]), "world_triangles": len(geo["triangles"]),
                              "reproduced_frustum_relation": measured["relation"],
                              "actor_results": measured["actors"], "numeric_first_hit_checks": frame_ray_checks,
                              "fixed_view_evidence_copies_identical": fixed_matches})
        print(f"STEP62_GEOMETRY_AUDIT frame={frame} relation={measured['relation']} first_hit_checks={frame_ray_checks}", flush=True)
    result = {
        "schema": "dancemotion.step62.return_geometry_audit.v1",
        "status": "COPIED_MESH_AND_RAY_CROSSCHECK_PASSED" if not failures else "GEOMETRY_CROSSCHECK_FAILED",
        "failures": failures, "frames": frame_results,
        "joint_segment_nearest_hit_checks": joint_rays,
        "surface_segment_nearest_hit_checks": surface_rays,
        "surface_target_projections_recomputed": surface_projections,
        "outside_surface_targets_independently_reprojected": outside_surfaces,
        "max_domain_numeric_difference": max_domain_delta,
        "max_first_hit_distance_difference_m": max_ray_delta,
        "max_surface_target_distance_difference_m": max_target_distance_delta,
        "max_surface_projection_difference_px": max_target_projection,
        "limits": [
            "Frustum reproduction reuses the hash-identified Step62 clipping implementation; it is not a second clipping algorithm.",
            "Ray nearest-hit distances use a separately written NumPy Moller-Trumbore implementation over saved evaluated triangles.",
            "This ray cross-check does not independently validate every inherited boundary/unresolved classification rule or continuous motion.",
            "No fresh Blender scene extraction, .blend revalidation, simulation, rendering, or learned inference was run."
        ]
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "frames"}, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
