"""Evaluate retained accepted ten-person source and inherited camera paths."""
from __future__ import annotations
import copy
import hashlib
import itertools
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
from feasibility import OUT, WORK, ROOT, evaluate, box_stage, recorded_motion

sys.path.insert(0, str(ROOT / "tools/capture_step40"))
import capture_cameras as cams

SELECTED = [701,725,749,773,797]
PATH_FRAMES = list(range(701,798,4))


def path_analysis(request, clip, boxes):
    rows = []
    r = request["added_cameras"][0]
    for f in PATH_FRAMES:
        frame = clip["frames"][f-1]
        origin, target = cams.pose_at(r["trajectory"],frame["time_seconds"])
        o = r["optics"]
        camera = {"location_m":origin,"target_m":target}
        rig = {"resolution":o["resolution"],"lens_mm":o["lens"],"sensor_width_mm":o["sensor_width"]}
        center = np.asarray(origin)
        room_gap = min(8-abs(origin[0]),6-abs(origin[1]),origin[2],4-origin[2])
        person_rows = []
        for j,person in enumerate(frame["people"]):
            lo,hi = boxes[f-1,j]
            gap = float(np.linalg.norm(np.maximum.reduce([lo-center,center-hi,np.zeros(3)])))
            pixels = np.asarray([box_stage.project(p,camera,rig) for p in itertools.product(*zip(lo,hi))])
            w,h = o["resolution"]
            minimum_margin = float(np.minimum.reduce([pixels[:,0]/w,1-pixels[:,0]/w,pixels[:,1]/h,1-pixels[:,1]/h]).min())
            depth_low,depth_high = float(pixels[:,2].min()),float(pixels[:,2].max())
            u_low,u_high=float(pixels[:,0].min()),float(pixels[:,0].max())
            v_low,v_high=float(pixels[:,1].min()),float(pixels[:,1].max())
            envelope_in_image = u_low>=0 and u_high<=w and v_low>=0 and v_high<=h
            envelope_entirely_outside = u_high<0 or u_low>w or v_high<0 or v_low>h
            person_rows.append({"id":person["id"],"camera_to_actor_box_clearance_m":gap,
                                "minimum_normalized_envelope_margin":minimum_margin,
                                "envelope_inside_image":envelope_in_image,
                                "envelope_entirely_outside_image":envelope_entirely_outside,
                                "u_bounds_px":[u_low,u_high],"v_bounds_px":[v_low,v_high],
                                "depth_bounds_m":[depth_low,depth_high]})
        rows.append({"source_frame":f,"time_seconds":frame["time_seconds"],"location_m":origin,"target_m":target,
                     "camera_room_clearance_m":room_gap,"people":person_rows})
    return {"path_frames":PATH_FRAMES,"selected_capture_frames":SELECTED,
            "path":r,
            "minimum_camera_room_clearance_m":min(x["camera_room_clearance_m"] for x in rows),
            "minimum_camera_actor_box_clearance_m":min(p["camera_to_actor_box_clearance_m"] for x in rows for p in x["people"]),
            "minimum_normalized_envelope_margin":min(p["minimum_normalized_envelope_margin"] for x in rows for p in x["people"]),
            "depth_range_m":[min(p["depth_bounds_m"][0] for x in rows for p in x["people"]),max(p["depth_bounds_m"][1] for x in rows for p in x["people"])],
            "selected_domain_summary":[{"source_frame":x["source_frame"],
                "fully_in_image_envelopes":[p["id"] for p in x["people"] if p["envelope_inside_image"]],
                "entirely_outside_envelopes":[p["id"] for p in x["people"] if p["envelope_entirely_outside_image"]],
                "boundary_crossing_envelopes":[p["id"] for p in x["people"] if not p["envelope_inside_image"] and not p["envelope_entirely_outside_image"]]}
                for x in rows if x["source_frame"] in SELECTED],
            "all_reference_sample_details":rows}


def main():
    archive = WORK / "recovered/step52_ten_smoke_return.zip"
    with zipfile.ZipFile(archive) as z:
        request = json.loads(z.read("data/step52_ten/instances.json"))
        source_bytes = z.read("data/physics_step52_ten.json")
        source = json.loads(source_bytes)
        report_bytes = z.read("data/physics_step52_ten_inspection_report.json")
        report = json.loads(report_bytes)
        smoke = json.loads(z.read("data/step52_ten/smoke_report.json"))
    assert hashlib.sha256(source_bytes).hexdigest() == report["source_sha256"]
    expected, receipt = recorded_motion.compile_instances(ROOT,request)
    assert source == expected, "Accepted ten source differs from current exact recording compiler"
    assert request == json.loads((WORK / "step52_source/examples/instances_10.json").read_text())
    cache = np.load(OUT / "base_envelopes.npz")
    base = {k:cache[k] for k in cache.files}
    bounds = evaluate(request,base,source["stage"])
    entries = request["instances"]
    boxes = np.stack([base[e["trial"]]+np.array([*e["translation_xy_m"],0.])[None,None,:]
                      for e in entries],axis=1)
    request60 = json.loads((WORK / "step60_source/camera_request.json").read_text())
    request57 = copy.deepcopy(request60)
    request57["added_cameras"][0]["id"] = "camera_probe_001"
    request57["camera_order"] = ["camera_probe_001"]
    for k,loc in zip(request57["added_cameras"][0]["trajectory"]["knots"],[[4.,-4.,2.2],[4.,-4.,2.2],[3.4,-4.,2.2],[3.4,-4.,2.2]]):
        k["location_m"] = loc
    analyses = {}
    for name,r in [("step60",request60),("step57",request57)]:
        r["source_manifest"] = report["source_manifest"]
        r["source_sha256"] = report["source_sha256"]
        r["inspection_report"] = "data/physics_step52_ten_inspection_report.json"
        r["inspection_report_sha256"] = hashlib.sha256(report_bytes).hexdigest()
        result = path_analysis(r,source,boxes)
        bundle = {"clip":source,"report":report,"camera_request":r}
        try:
            result["legacy_v1_shared_clearance"] = cams.sampled_clearance(bundle,[source["frames"][f-1] for f in PATH_FRAMES])
            result["legacy_v1_passes"] = True
        except ValueError as exc:
            result["legacy_v1_passes"] = False
            result["legacy_v1_error"] = str(exc)
        r["schema"] = cams.DOMAIN_SCHEMA
        r["framing_requirements"] = {}
        result["explicit_v2_partial_domain_shared_clearance"] = cams.sampled_clearance(bundle,[source["frames"][f-1] for f in PATH_FRAMES])
        analyses[name] = result
    proof = {
        "schema":"dancemotion.step65.accepted_ten_source_feasibility.v1",
        "native_execution_performed":False,
        "accepted_archive_sha256":hashlib.sha256(archive.read_bytes()).hexdigest(),
        "accepted_source_sha256":report["source_sha256"],
        "accepted_blend_sha256":report["blend_sha256"],
        "existing_native_status":report["status"],
        "existing_smoke_status":smoke["status"],
        "existing_native_smoke_frames":smoke["source_frames"],
        "recompiled_source_equal_accepted":True,
        "accepted_request_equal_existing_step52_ten_example":True,
        "unchanged_recording_inputs":receipt["input_sha256"],
        "fixed_full_source_bounds":bounds,
        "recorded_floor_measurement_m":report["box_stage"]["source_analysis"]["minimum_active_surface_clearance_m"],
        "camera_path_candidates":analyses,
        "proposed_selected_frames":SELECTED,
        "proposed_original_times_s":[source["frames"][f-1]["time_seconds"] for f in SELECTED],
        "presentation_fps":None,
        "limits":["Recorded floor penetration remains an inherited measured outcome, not a repaired state.",
                  "Per-saved-frame conservative envelope disjointness is not continuous-time or interacting dynamics certification.",
                  "Camera envelope projection is not material-point exposure or image-based inference.",
                  "An inherited moving path on the ten-actor source is a new camera-view experiment; prior two-person acceptance does not certify new RGB."]
    }
    (OUT / "accepted_ten_request.json").write_text(json.dumps(request,indent=2)+"\n")
    (OUT / "accepted_ten_feasibility.json").write_text(json.dumps(proof,indent=2)+"\n")
    print(json.dumps({"source_equal":True,"source_sha256":report["source_sha256"],
          "minimum_pair":bounds["minimum_pair"],"minimum_wall_ceiling_gap_m":bounds["minimum_wall_ceiling_clearance_m"],
          "fixed_camera_margins":{k:v["minimum_normalized_margin"] for k,v in bounds["fixed_cameras"].items()},
          "paths":{k:{kk:vv for kk,vv in v.items() if kk not in ("all_reference_sample_details","path","path_frames")} for k,v in analyses.items()}},indent=2))


if __name__ == "__main__":
    main()
